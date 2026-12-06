"""차체 내부 한정 점광 검출 + 소등 판정 (E49)

문제: 기존 점광 검출은 크롭 전체를 봐서 '차 밖' 불빛(가로등, 옆 차 램프, 노면 반사)을 점광으로 센다.
      그래서 진짜 소등 차량(라벨 OFF 2건)도 점광이 있다고 판정되어 놓쳤다.

해법
 1) 차체 영역 추정: GrabCut(박스 초기화) + 어두운 픽셀 우선 → 차량 실루엣 근사
 2) 점광은 **차체 안쪽 + 하단 45%**에서만 센다(램프 위치 prior)
 3) 점광이 전혀 없고, 차체가 주변 노면보다 어두우면 → 소등 후보
평가: 실제 ITS 라벨 81건(ON 47 / OFF 2 / UNK 32)
출력: results/inside_spot_eval.json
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


def vehicle_mask(crop, iters=2):
    """GrabCut으로 차체 근사 마스크."""
    h, w = crop.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    rect = (max(0, int(w * 0.06)), max(0, int(h * 0.06)), max(4, int(w * 0.88)), max(4, int(h * 0.88)))
    try:
        cv2.grabCut(crop, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
        m = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    except Exception:
        m = np.ones((h, w), np.uint8)
    if m.sum() < 10:
        m = np.ones((h, w), np.uint8)
    return m


def inside_spot(crop):
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    m = vehicle_mask(crop)
    # 하단 45% + 차체 마스크 안쪽만
    band = np.zeros_like(m)
    band[int(h * 0.55):, :] = 1
    roi = (m & band).astype(np.uint8)
    if roi.sum() < 8:
        roi = band
    body_v = float(np.percentile(v[roi > 0], 50)) if roi.sum() > 0 else float(np.median(v))
    road = float(np.percentile(v[m == 0], 50)) if (m == 0).sum() > 8 else body_v
    vb = cv2.medianBlur(v, 15).astype(np.int16)
    ex = np.maximum(v.astype(np.int16) - vb, np.minimum(v.astype(np.int16) - int(body_v), 120))
    ex[roi == 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(((ex >= 35) & (v >= 160)).astype(np.uint8) * 255, 8)
    best = 0; area_best = 0
    for k in range(1, n):
        a = int(st[k, cv2.CC_STAT_AREA])
        if a < 1 or a > max(6, int(0.05 * h * w)):
            continue
        e = int(ex[lab == k].max())
        if e > best:
            best, area_best = e, a
    return {"inside_excess": best, "inside_area": area_best,
            "body_v": round(body_v, 1), "road_v": round(road, 1),
            "body_darker": round(road - body_v, 1),
            "roi_frac": round(float(roi.mean()), 3), "h": h, "w": w}


def main():
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    data = []
    for r in rows:
        i = int(r["idx"])
        human = HUMAN.get(i)
        if human is None:
            continue
        img = L.read_image(AUD / r["crop"])
        f = inside_spot(img)
        if f is None:
            continue
        data.append({"idx": i, "w": int(r["width"]), "human": human, **f})

    out = {"n": len(data),
           "human": {k: sum(1 for d in data if d["human"] == k) for k in ("ON", "OFF", "UNK")}}
    sweep = []
    for thr in (25, 35, 45):
        on = [d for d in data if d["human"] == "ON"]
        off = [d for d in data if d["human"] == "OFF"]
        on_hit = sum(1 for d in on if d["inside_excess"] >= thr)
        off_hit = sum(1 for d in off if d["inside_excess"] >= thr)
        sweep.append({"excess_thr": thr,
                      "on_recall": round(on_hit / max(1, len(on)), 3),
                      "off_called_on": round(off_hit / max(1, len(off)), 3)})
    out["sweep"] = sweep
    # OFF 후보 조건: 점광 없음 + 차체가 노면보다 어두움
    cands = [d for d in data if d["inside_excess"] < 35]
    out["no_inside_spot"] = len(cands)
    out["no_spot_by_human"] = {k: sum(1 for d in cands if d["human"] == k) for k in ("ON", "OFF", "UNK")}
    out["off_details"] = [d for d in data if d["human"] == "OFF"]
    (ROOT / "results" / "inside_spot_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
