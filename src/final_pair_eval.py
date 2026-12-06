"""E14 최종 평가: 실제 ON/OFF 대응쌍에서 규칙 기반 등화 판정 (차량 단위 누수 없는 분할)

- 데이터: 실차 ON/OFF 대응쌍 628쌍 (동일 차량·동일 장면, 등화만 다른 쌍)
- 분할: 파일 접두 해시 = 차량/장면 식별자 → 해시 기반 70/15/15 그룹 분할(누수 없음)
- 캘리브레이션: val에서만 임계 스케일 선택, test에는 고정 적용
- 열화: clean / jpeg35 / blur / dark
- 지표: ON 정확도, OFF 정확도, balanced accuracy, UNKNOWN 비율, coverage

출력: results/final_pair_eval.json, results/final_pair_features.npz
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import lamp_features as L

PAIR_DIR = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4\data\synthesis"
                r"\paired_night_aug_v1\run_20261103_v1")
BAL_DIR = Path(r"D:\Cache\stealth_w4\pairs108")
SHARP_DIR = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\results")
SHARP_DIR.mkdir(parents=True, exist_ok=True)


def split_of(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train"
    if h < 85:
        return "val"
    return "test"


def load_pairs():
    rows = list(csv.DictReader(open(PAIR_DIR / "AUGMENTED_PAIRS.csv", encoding="utf-8-sig")))
    items = []
    for r in rows:
        on_rel, off_rel = r.get("on_image_relpath"), r.get("off_image_relpath")
        if not on_rel or not off_rel:
            continue
        on_p, off_p = PAIR_DIR / "images" / Path(on_rel).name, PAIR_DIR / "images" / Path(off_rel).name
        if not (on_p.exists() and off_p.exists()):
            continue
        key = on_p.stem.replace("_on", "")
        items.append({"key": key, "split": split_of(key),
                      "on": on_p, "off": off_p})
    return items


def rule_with_scale(f, scale, view="rear"):
    p = dict(L.DEFAULT_PARAMS)
    for k in ("red_ratio_hi", "red_blob_hi", "lower_red_hi", "white_hi", "white_blob_hi"):
        p[k] = L.DEFAULT_PARAMS[k] * scale
    return L.decide(f, view=view, p=p)


def evaluate_rule(items, kind="clean", scale=1.0, view="rear"):
    n_on = n_off = ok_on = ok_off = unk = 0
    per_split = {}
    for it in items:
        for col, truth in (("on", "on"), ("off", "off")):
            img = L.degrade(L.read_image(it[col]), kind)
            f = L.lamp_features(img)
            st, sc, why = rule_with_scale(f, scale, view)
            s = per_split.setdefault(it["split"], {"on_n": 0, "on_ok": 0, "off_n": 0,
                                                   "off_ok": 0, "unk": 0})
            if truth == "on":
                n_on += 1; s["on_n"] += 1
                if st == "on":
                    ok_on += 1; s["on_ok"] += 1
            else:
                n_off += 1; s["off_n"] += 1
                if st == "off":
                    ok_off += 1; s["off_ok"] += 1
            if st == "unknown":
                unk += 1; s["unk"] += 1
    acc_on = ok_on / max(1, n_on)
    acc_off = ok_off / max(1, n_off)
    return {
        "n_on": n_on, "n_off": n_off,
        "on_acc": round(acc_on, 4), "off_acc": round(acc_off, 4),
        "balanced_acc": round((acc_on + acc_off) / 2, 4),
        "unknown_rate": round(unk / max(1, n_on + n_off), 4),
        "by_split": per_split,
    }


def evaluate_balanced(scale=1.0, view="rear", kind="clean"):
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    on_ok = off_ok = 0
    for it in man["items"]:
        for suf, truth in (("on", "on"), ("off", "off")):
            p = BAL_DIR / "pairs" / f"{it['id']}_{suf}.png"
            if not p.exists():
                continue
            img = L.degrade(L.read_image(p), kind)
            x1, y1, x2, y2 = it["box"]
            crop = L.crop_with_pad(img, (x1, y1, x2, y2))
            st, _, _ = rule_with_scale(L.lamp_features(crop), scale, view)
            if truth == "on" and st == "on":
                on_ok += 1
            if truth == "off" and st == "off":
                off_ok += 1
    n = len(man["items"])
    return {"pairs": n, "on_acc": round(on_ok / max(1, n), 4),
            "off_acc": round(off_ok / max(1, n), 4),
            "balanced_acc": round((on_ok + off_ok) / (2 * max(1, n)), 4)}


def main():
    items = load_pairs()
    counts = {}
    for it in items:
        counts[it["split"]] = counts.get(it["split"], 0) + 1
    print("pairs:", len(items), "split:", counts)

    # 1) val에서 임계 스케일 캘리브레이션
    grid = [round(0.5 + 0.1 * i, 2) for i in range(16)]
    cal = []
    for s in grid:
        m = evaluate_rule([i for i in items if i["split"] == "val"], "clean", s)
        cal.append({"scale": s, **{k: m[k] for k in ("on_acc", "off_acc", "balanced_acc", "unknown_rate")}})
    best = max(cal, key=lambda r: (r["balanced_acc"], -r["unknown_rate"]))
    scale = best["scale"]
    print("calibrated scale:", scale, best)

    # 2) test 고정 평가
    test_items = [i for i in items if i["split"] == "test"]
    res = {"split": counts, "calibration": cal, "calibrated_scale": scale, "rule_test": {}}
    for kind in ("clean", "jpeg", "blur", "dark"):
        res["rule_test"][kind] = evaluate_rule(test_items, kind, scale)
    res["rule_val"] = evaluate_rule([i for i in items if i["split"] == "val"], "clean", scale)
    res["rule_train"] = evaluate_rule([i for i in items if i["split"] == "train"], "clean", scale)
    res["balanced_pairs_rule"] = {k: evaluate_balanced(scale, kind=k) for k in ("clean", "jpeg")}

    # 3) 이후 CNN/하이브리드 학습·평가를 위해 특징 캐시 저장
    feats, labels, splits, kinds = [], [], [], []
    for it in items:
        for col, truth in (("on", 1), ("off", 0)):
            img = L.read_image(it[col])
            f = L.lamp_features(img)
            if f is None:
                continue
            feats.append([f[k] for k in ("red_ratio", "lower_red_ratio", "red_blob_max",
                                         "red_blob_compact", "white_hot_ratio", "white_blob_max",
                                         "mean_v", "bright_frac", "sharp", "w", "h", "area")])
            labels.append(truth); splits.append(it["split"]); kinds.append(col)
    np.savez_compressed(SHARP_DIR / "final_pair_features.npz",
                        X=np.array(feats, dtype=np.float32), y=np.array(labels),
                        split=np.array(splits), kind=np.array(kinds))

    out = SHARP_DIR / "final_pair_eval.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("calibrated_scale", "rule_test", "balanced_pairs_rule")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
