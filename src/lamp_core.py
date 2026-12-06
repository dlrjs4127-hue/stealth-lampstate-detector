"""램프 코어 검출 (E53) — '점광 코어 + 주변 어두움' 조건

진단: 기존 규칙은 램프를 지워도(inpaint) 여전히 ON이라고 했다 → 차체 하이라이트·배경을 램프로 보고 있었다.
해법: 점광은 (a) 국소 최대, (b) 코어가 압축, (c) **코어 주변 고리가 어둡다**는 성질을 요구한다.
      차체 하이라이트는 주변도 밝으므로 (c)에서 탈락한다.
평가: 실제 ON 크롭 47건의 원본 vs 램프 제거(inpaint) → 규칙이 램프 유무를 따라가는가
출력: results/lamp_core_eval.json
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
import lamp_features as L
from eval_its_labelset import HUMAN

AUD = ROOT / "runs_audit" / "20261206_2221"
P = {"v_core": 200, "ring_ratio": 0.62, "min_area": 1, "max_area_frac": 0.02, "fill": 0.30}


def core_lamp(crop, p=P):
    """점광 코어를 찾고 서명(색)을 확인한다."""
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    area = h * w
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    cand = ((v >= p["v_core"])).astype(np.uint8) * 255
    # 차체 영역 + 하단 55% 밴드로 제한 (가로등·노면 반사 배제)
    try:
        gc = np.zeros((h, w), np.uint8)
        rect = (max(0, int(w * 0.06)), max(0, int(h * 0.06)),
                max(4, int(w * 0.88)), max(4, int(h * 0.88)))
        cv2.grabCut(crop, gc, rect, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                    2, cv2.GC_INIT_WITH_RECT)
        body = np.isin(gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    except Exception:
        body = np.ones((h, w), np.uint8)
    band = np.zeros((h, w), np.uint8); band[int(h * 0.45):, :] = 1
    allow = (body & band).astype(np.uint8)
    if allow.sum() > 8:
        cand = (cand.astype(bool) & (allow > 0)).astype(np.uint8) * 255
    n, lab, st, cent = cv2.connectedComponentsWithStats(cand, 8)
    best = None
    for k in range(1, n):
        a = int(st[k, cv2.CC_STAT_AREA])
        if a < p["min_area"] or a > max(6, int(p["max_area_frac"] * area)):
            continue
        bw = max(1, int(st[k, cv2.CC_STAT_WIDTH])); bh = max(1, int(st[k, cv2.CC_STAT_HEIGHT]))
        fill = a / float(bw * bh)
        if fill < p["fill"]:
            continue
        m = (lab == k).astype(np.uint8)
        ring = cv2.dilate(m, np.ones((5, 5), np.uint8)) - m
        if ring.sum() < 4:
            continue
        vcore = float(np.percentile(v[m > 0], 90))
        vring = float(np.median(v[ring > 0]))
        if vring > p["ring_ratio"] * vcore:
            continue
        # 색 서명: 붉은 램프 또는 청백색 전조등
        rr = float(np.median(r[m > 0])); gg = float(np.median(g[m > 0])); bb = float(np.median(b[m > 0]))
        is_red = (rr - max(gg, bb)) >= 25
        is_cool = (bb >= 0.90 * rr) and (float(np.median(s[m > 0])) <= 60)
        if not (is_red or is_cool):
            continue
        score = (vcore - vring) * (1.0 if is_red else 0.8)
        if best is None or score > best["score"]:
            best = {"score": round(score, 1), "area": a, "vcore": round(vcore, 1),
                    "vring": round(vring, 1), "red": bool(is_red), "cool": bool(is_cool)}
    return best


def lamp_mask(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2].astype(np.int16), hsv[:, :, 1].astype(np.int16)
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) >= 25) & (r >= 90) & (s >= 80)
    cool = (v >= 215) & (s <= 60) & (b.astype(np.float32) >= 0.85 * r)
    m = ((red | cool).astype(np.uint8)) * 255
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2) if m.sum() else None


def main():
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    res = {"tested": 0, "orig_detected": 0, "synth_off_detected": 0, "details": []}
    for r in rows:
        i = int(r["idx"])
        if HUMAN.get(i) != "ON":
            continue
        crop = L.read_image(AUD / r["crop"])
        if crop is None:
            continue
        res["tested"] += 1
        on = core_lamp(crop) is not None
        m = lamp_mask(crop)
        if m is None:
            continue
        removed = cv2.inpaint(crop, m, 3, cv2.INPAINT_TELEA)
        still = core_lamp(removed) is not None
        res["orig_detected"] += int(on)
        res["synth_off_detected"] += int(still)
        res["details"].append({"idx": i, "orig": on, "after_removal": still})
    n = max(1, res["tested"])
    out = {**{k: v for k, v in res.items() if k != "details"},
           "orig_detect_rate": round(res["orig_detected"] / n, 3),
           "leak_after_removal": round(res["synth_off_detected"] / n, 3),
           "lamp_specificity": round(1 - res["synth_off_detected"] / max(1, res["orig_detected"]), 3)}
    (ROOT / "results" / "lamp_core_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
