"""점광 기반 등화 검출 (E47) — 면적 비율 대신 국소 대비

문제: 기존 규칙은 '흰 픽셀 비율 ≥2%' 같은 면적 비율 임계를 쓴다.
      30×23px 차량에서 2×2px 램프는 0.6%라 절대 임계를 못 넘는다 → 점등 차를 소등으로 오판.
해법: 배경(median blur) 대비 밝기 초과(excess)로 점광을 찾는다.
      점광은 '주변보다 확실히 밝은 작은 덩어리'이므로 크기와 무관하게 검출된다.

평가: 실제 ITS 라벨 81건(사람 판정)에서 ON 재현율 / OFF 오경보 / 크기 구간별
출력: results/lamp_spot_eval.json
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lamp_features as L
from eval_its_labelset import HUMAN

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
AUD = ROOT / "runs_audit" / "20261206_2221"


def spot_features(crop):
    """배경 대비 점광 특징(크기 무관)."""
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    # 배경 기준: median blur(15)는 넓게 번진 불빛을 배경으로 흡수해 excess=0이 된다.
    # 따라서 '차체 밝기(60퍼센타일)'를 기준으로 쓰고, 더 엄격한 쪽(큰 excess)을 사용한다.
    vb_blur = cv2.medianBlur(v, 15).astype(np.int16)
    body = float(np.percentile(v, 60))
    ex_blur = v.astype(np.int16) - vb_blur
    ex_body = v.astype(np.int16) - int(body)
    excess = np.maximum(ex_blur, np.minimum(ex_body, 120))
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = (r - np.maximum(g, b) > 25) & (r > 90)
    bright = (v >= 165) & (excess >= 35)
    mask = ((bright | (red & (excess >= 20)))).astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    best_ex = 0; best_v = 0; cnt = 0; best_area = 0
    area = h * w
    for k in range(1, n):
        a = int(st[k, cv2.CC_STAT_AREA])
        if a < 1 or a > max(6, int(0.03 * area)):
            continue
        m = lab == k
        ex = int(excess[m].max()); vv = int(v[m].max())
        if ex < 25:
            continue
        cnt += 1
        if ex > best_ex:
            best_ex, best_v, best_area = ex, vv, a
    return {"n": cnt, "max_excess": best_ex, "max_v": best_v, "max_area": best_area,
            "h": h, "w": w}


def main():
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    data = []
    for r in rows:
        i = int(r["idx"])
        h = HUMAN.get(i)
        if h is None:
            continue
        img = L.read_image(AUD / r["crop"])
        f = spot_features(img)
        if f is None:
            continue
        data.append({"idx": i, "w": int(r["width"]), "human": h, **f})

    out = {"n": len(data), "human": {k: sum(1 for d in data if d["human"] == k) for k in ("ON", "OFF", "UNK")}}
    sweep = []
    for thr in (25, 35, 45, 55, 70, 90):
        on_hit = sum(1 for d in data if d["human"] == "ON" and d["max_excess"] >= thr)
        off_hit = sum(1 for d in data if d["human"] == "OFF" and d["max_excess"] >= thr)
        on_n = sum(1 for d in data if d["human"] == "ON")
        off_n = sum(1 for d in data if d["human"] == "OFF")
        sweep.append({"excess_thr": thr,
                      "on_recall": round(on_hit / max(1, on_n), 3),
                      "off_false_positive": round(off_hit / max(1, off_n), 3)})
    out["sweep"] = sweep

    # 크기 구간별 ON 재현율(임계 35)
    by_bucket = {}
    for b, lo, hi in (("big", 60, 999), ("mid", 45, 60), ("small", 0, 45)):
        sel = [d for d in data if lo <= d["w"] < hi]
        on = [d for d in sel if d["human"] == "ON"]
        by_bucket[b] = {"n": len(sel), "on_n": len(on),
                        "on_recall@35": round(sum(1 for d in on if d["max_excess"] >= 35) / max(1, len(on)), 3)}
    out["by_bucket"] = by_bucket
    (ROOT / "results" / "lamp_spot_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
