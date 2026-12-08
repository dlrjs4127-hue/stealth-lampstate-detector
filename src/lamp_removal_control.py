"""램프 제거 통제: 새 증거 규칙이 진짜 램프를 보는가 (E83)

가설: 새 규칙(포화 색광원 + 국소 대비)은 램프를 지우면 OFF로 뒤집힌다.
      기존 규칙(상자 안 최대 밝기/차체 평균)은 램프를 지워도 ON을 유지한다(특이도 0).

방법: 야간 실측 차량 중 점등 증거가 뚜렷한 30대를 골라
      램프 영역(포화 색/백색 픽셀)만 인페인팅으로 지운 뒤 두 규칙을 다시 적용한다.

사용
  python src/lamp_removal_control.py --n 30
산출물
  results/lamp_removal_control.json
  runs_anomaly/_audit/sheet_removal_before_after.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
AUD = ROOT / "runs_anomaly" / "_audit"


def read(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def feats(img, box):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    crop = img[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    bgr = crop.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    sat = v - mn
    band = slice(int(h * 0.45), h)
    lamp = ((v >= 190) & (sat >= 40)) | (v >= 235)
    red = (r >= 175) & ((r - np.maximum(g, b)) >= 40)
    body = v[: max(1, int(h * 0.40))]
    return {
        "lamp_px": int(lamp[band].sum()),
        "red_px": int(red[band].sum()),
        "band_max": int(v[band].max()),
        "body_mean": float(body.mean()),
        "box_max": int(v.max()),
    }


def new_rule(f) -> bool:
    return f["red_px"] >= 3 or f["lamp_px"] >= 3


def old_rule_max(f) -> bool:
    return f["box_max"] >= 200


def old_rule_mean(f) -> bool:
    return f["body_mean"] >= 95


def lamp_mask(box_img):
    bgr = box_img.astype(np.int16)
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    m = (((v >= 175) & ((v - mn) >= 35)) | (v >= 225)).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), 1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    census = json.loads((RES / "lamp_census.json").read_text(encoding="utf-8"))
    run = ROOT / census["run"]
    # 후보는 census json 에서 다시 모은다 (기존 결과 재사용)
    prov = ROOT / "runs_anomaly" / "_audit" / "census_items.json"
    if prov.exists():
        items = json.loads(prov.read_text(encoding="utf-8"))
    else:
        print("census_items.json 이 없습니다. lamp_census.py --dump-items 로 먼저 저장하세요.")
        return
    strong = [i for i in items if i["state"] == "on_strong"]
    random.Random(a.seed).shuffle(strong)
    pick = strong[: a.n]

    rows = []
    before, after = [], []
    for it in pick:
        src = read(run / "frames" / it["cam"] / it["file"])
        if src is None:
            continue
        x1, y1, x2, y2 = it["box"]
        crop = src[y1:y2, x1:x2].copy()
        m = lamp_mask(crop)
        cov = int(m.sum())
        dead = cv2.inpaint(crop, m, 4, cv2.INPAINT_TELEA) if cov else crop
        f0 = feats(src, it["box"])
        img2 = src.copy()
        img2[y1:y2, x1:x2] = dead
        f1 = feats(img2, it["box"])
        rows.append({
            "cam": it["cam"], "file": it["file"], "box": it["box"], "mask_px": cov,
            "new_before": new_rule(f0), "new_after": new_rule(f1),
            "oldmax_before": old_rule_max(f0), "oldmax_after": old_rule_max(f1),
            "oldmean_before": old_rule_mean(f0), "oldmean_after": old_rule_mean(f1),
            "contrast_before": round(f0["band_max"] - f0["body_mean"], 1),
            "contrast_after": round(f1["band_max"] - f1["body_mean"], 1),
            "lamp_before": f0["lamp_px"], "lamp_after": f1["lamp_px"],
        })
        before.append(crop)
        after.append(dead)

    n = len(rows)
    def rate(key_before, key_after, flip_to_on=True):
        flipped = sum(1 for r in rows if r[key_before] != r[key_after])
        return round(flipped / max(n, 1), 3)

    out = {
        "n": n,
        "new_rule_flip_rate": rate("new_before", "new_after"),
        "old_max_rule_flip_rate": rate("oldmax_before", "oldmax_after"),
        "old_mean_rule_flip_rate": rate("oldmean_before", "oldmean_after"),
        "mean_contrast_before": round(float(np.mean([r["contrast_before"] for r in rows])), 1),
        "mean_contrast_after": round(float(np.mean([r["contrast_after"] for r in rows])), 1),
        "mean_lamp_before": round(float(np.mean([r["lamp_before"] for r in rows])), 1),
        "mean_lamp_after": round(float(np.mean([r["lamp_after"] for r in rows])), 1),
        "rows": rows,
    }
    (RES / "lamp_removal_control.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False))

    # before/after 대조 시트
    AUD.mkdir(parents=True, exist_ok=True)
    cols, cell = 6, 150
    n_show = min(24, n)
    img = np.full(((n_show + cols - 1) // cols * (cell + 22) * 2, cols * cell, 3), 245, np.uint8)
    for i in range(n_show):
        for j, pile in enumerate((before, after)):
            crop = cv2.resize(pile[i], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            sc = min(cell / crop.shape[1], cell / crop.shape[0])
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))))
            rr, cc = divmod(i, cols)
            y0 = (rr * (cell + 22) * 2 if j == 0 else rr * (cell + 22) * 2 + cell + 22) if False else \
                 rr * (cell + 22) + j * ((n_show + cols - 1) // cols) * (cell + 22)
            x0 = cc * cell
            img[y0 + 18:y0 + 18 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
            cv2.putText(img, f"{i} {'orig' if j == 0 else 'lamps removed'}", (x0 + 2, y0 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(
        str(AUD / "sheet_removal_before_after.jpg"))
    print("sheet", AUD / "sheet_removal_before_after.jpg")


if __name__ == "__main__":
    main()
