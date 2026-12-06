"""라벨·데이터 감사 (E17)

감사 대상
  1) 실차 ON/OFF 대응쌍 628쌍
     - 차량이 실제로 있는가(COCO 검출)
     - ON/OFF 라벨이 뒤집힌 것으로 보이는 쌍이 있는가(규칙·CNN 합의 기준)
     - 두 이미지의 판정이 동일한(=신호가 없는) 쌍
     - 장면 밝기가 크게 달라 '램프만 다른 쌍'이 아닌 것
  2) 램프 통제쌍 20쌍
     - 실제 변경 픽셀이 주어진 박스 안에 있는가(IoU)

출력: results/label_audit.json, results/audit_suspects.jsonl, report/figs/audit_*.jpg
"""
import json
from pathlib import Path

import cv2
import numpy as np

import lamp_features as L
from final_pair_eval_io import load_pairs, BAL_DIR, PAIR_DIR, RES

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
FIG = ROOT / "report" / "figs"
FIG.mkdir(parents=True, exist_ok=True)


def rule_state(img):
    st, sc, why = L.decide(L.lamp_features(img))
    return st, sc


def main():
    import torch
    from final_train_lamp_cnn import LampCNN as TorchCNN, to_tensor, MODELS


    net = TorchCNN()
    net.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt", map_location="cpu"))
    net.eval()


    items = load_pairs()
    rows = []
    with torch.no_grad():
        for i, it in enumerate(items):
            rec = {"key": it["key"], "split": it["split"]}
            for col in ("on", "off"):
                img = L.read_image(it[col])
                if img is None:
                    rec[col] = {"error": "read_fail"}
                    continue
                f = L.lamp_features(img)
                st, sc = rule_state(img)
                p = float(torch.sigmoid(net(to_tensor(img)[None])).item())
                # 65x92 같은 초소형 크롭은 COCO 검출이 구조적으로 실패하므로
                # 차량 유무는 가장자리 에너지와 채도 분산으로 근사 판정한다.
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                edge = float(cv2.Laplacian(g, cv2.CV_64F).var())
                sat = float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1].std())
                nbox = 1 if (edge > 25 and sat > 12) else 0
                rec[col] = {"rule": st, "rule_score": round(float(sc), 3), "cnn_p": round(p, 3),
                            "n_veh": int(nbox), "w": f["w"] if f else 0,
                            "mean_v": round(f["mean_v"], 1) if f else 0,
                            "sharp": round(f["sharp"], 1) if f else 0}
            if "error" in rec.get("on", {}) or "error" in rec.get("off", {}):
                rec["flags"] = ["read_fail"]
                rows.append(rec)
                continue

            on, off = rec["on"], rec["off"]
            flags = []
            if on["n_veh"] == 0 and off["n_veh"] == 0:
                flags.append("no_vehicle_both")
            # 라벨 반전 의심: ON 이미지를 OFF로, OFF 이미지를 ON으로 판정
            if on["cnn_p"] < 0.35 and off["cnn_p"] > 0.65:
                flags.append("label_swap_cnn")
            if on["rule"] == "off" and off["rule"] == "on":
                flags.append("label_swap_rule")
            # 신호 없음: 두 이미지의 CNN 확률 차이가 작다
            if abs(on["cnn_p"] - off["cnn_p"]) < 0.05:
                flags.append("no_signal_cnn")
            if abs(on["mean_v"] - off["mean_v"]) > 45:
                flags.append("scene_changed_brightness")
            rec["flags"] = flags
            rec["cnn_delta"] = round(on["cnn_p"] - off["cnn_p"], 3)
            rows.append(rec)
            if i % 100 == 0:
                print(f"{i}/{len(items)}", flush=True)

    # 통제쌍 감사: 변경 픽셀 vs 주어진 박스
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    ctrl = []
    for it in man["items"]:
        a_p = BAL_DIR / "pairs" / f"{it['id']}_on.png"
        b_p = BAL_DIR / "pairs" / f"{it['id']}_off.png"
        a, b = L.read_image(a_p), L.read_image(b_p)
        if a is None or b is None:
            ctrl.append({"id": it["id"], "error": "read_fail"})
            continue
        if a.shape != b.shape:
            ctrl.append({"id": it["id"], "error": "shape_mismatch"})
            continue
        d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
        ys, xs = np.where(d > 12)
        if len(xs) == 0:
            ctrl.append({"id": it["id"], "iou": 0.0, "note": "no_change"})
            continue
        db = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        gb = [int(v) for v in it["box"]]
        ix = max(0, min(db[2], gb[2]) - max(db[0], gb[0]))
        iy = max(0, min(db[3], gb[3]) - max(db[1], gb[1]))
        inter = ix * iy
        ua = (db[2] - db[0]) * (db[3] - db[1]) + (gb[2] - gb[0]) * (gb[3] - gb[1]) - inter
        ctrl.append({"id": it["id"], "iou": round(inter / max(1, ua), 3),
                     "diff_box": db, "label_box": gb,
                     "changed_px": int((d > 12).sum())})

    # 집계
    flag_count = {}
    for r in rows:
        for f in r["flags"]:
            flag_count[f] = flag_count.get(f, 0) + 1
    by_split = {}
    for r in rows:
        v = by_split.setdefault(r["split"], {"n": 0, "flagged": 0})
        v["n"] += 1
        if r["flags"]:
            v["flagged"] += 1
    summary = {
        "pairs": len(rows),
        "flag_counts": flag_count,
        "flagged_pairs": sum(1 for r in rows if r["flags"]),
        "flagged_ratio": round(sum(1 for r in rows if r["flags"]) / max(1, len(rows)), 4),
        "by_split": by_split,
        "control_pairs": {
            "n": len(ctrl),
            "iou_below_0_3": sum(1 for c in ctrl if c.get("iou", 1) < 0.3),
            "no_change": sum(1 for c in ctrl if c.get("note") == "no_change"),
            "median_iou": round(float(np.median([c.get("iou", 0) for c in ctrl])), 3),
        },
    }
    (RES / "label_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    (RES / "audit_pairs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (RES / "audit_control.json").write_text(json.dumps(ctrl, ensure_ascii=False, indent=2),
                                            encoding="utf-8")

    # 의심 쌍 콘택트시트 (사람이 직접 확인)
    sus = [r for r in rows if "label_swap_cnn" in r["flags"] or "label_swap_rule" in r["flags"]
           or "no_vehicle_both" in r["flags"]]
    sus = sus[:12]
    tiles = []
    for r in sus:
        it = next(x for x in items if x["key"] == r["key"])
        a, b = L.read_image(it["off"]), L.read_image(it["on"])
        if a is None or b is None:
            continue
        h = 110
        a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
        b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
        w = max(a.shape[1], b.shape[1])
        pa = np.full((h, w, 3), 255, np.uint8); pa[:, :a.shape[1]] = a
        pb = np.full((h, w, 3), 255, np.uint8); pb[:, :b.shape[1]] = b
        tile = np.hstack([pa, np.full((h, 4, 3), 255, np.uint8), pb])
        lab = f"{r['key'][:6]} offp{r['off']['cnn_p']:.2f} onp{r['on']['cnn_p']:.2f}"
        cv2.putText(tile, lab, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if tiles:
        W = max(t.shape[1] for t in tiles)
        tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
        sheet = np.vstack(tiles)
        cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(
            str(FIG / "audit_suspects.jpg"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
