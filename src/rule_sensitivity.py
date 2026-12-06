"""규칙 민감도 검증 — 실제 ITS 크롭에서 램프만 제거 (E52)

방법: 사람이 ON으로 라벨한 실제 ITS 크롭에서 램프 픽셀(붉은/청백색 서명)을 마스크→inpaint로 제거한 뒤
      같은 규칙(점광·색서명)을 적용한다.
의미: 등화 외 모든 것(차체·배경·조명·노이즈)을 고정하고 램프 유무만 바꾼 통제 실험이므로,
      "규칙이 램프를 보고 판정하는가"를 ITS 도메인에서 직접 측정할 수 있다.
한계: inpaint 자국이 남고, 실제 소등 차량의 램프 하우징 반사를 재현하지는 못한다.

출력: results/rule_sensitivity.json, runs_audit/<stamp>/sensitivity_sheet.jpg
"""
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
import lamp_features as L
from eval_its_labelset import HUMAN
from lamp_signature_cool import signature
from lamp_spot import spot_features

AUD = ROOT / "runs_audit" / "20261206_2221"


def lamp_mask(crop):
    """붉은/청백색 램프 픽셀 마스크(넉넉히)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2].astype(np.int16), hsv[:, :, 1].astype(np.int16)
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) >= 25) & (r >= 90) & (s >= 80)
    cool = (v >= 215) & (s <= 60) & (b.astype(np.float32) >= 0.85 * r)
    m = ((red | cool).astype(np.uint8)) * 255
    if m.sum() == 0:
        return None
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2)


def main():
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    res = {"tested": 0, "orig_on": 0, "orig_off_candidate": 0,
           "synth_off_detected": 0, "synth_on_preserved": 0, "details": []}
    tiles = []
    for r in rows:
        i = int(r["idx"])
        if HUMAN.get(i) != "ON":
            continue
        path = AUD / r["crop"]
        crop = L.read_image(path)
        if crop is None:
            continue
        f0 = signature(crop)
        s0 = spot_features(crop)
        on_before = bool(f0 and f0["has_lamp"]) or bool(s0 and s0["max_excess"] >= 35)
        m = lamp_mask(crop)
        res["tested"] += 1
        if on_before:
            res["orig_on"] += 1
        if m is None:
            continue
        removed = cv2.inpaint(crop, m, 3, cv2.INPAINT_TELEA)
        f1 = signature(removed)
        s1 = spot_features(removed)
        off_after = not ((f1 and f1["has_lamp"]) or (s1 and s1["max_excess"] >= 35))
        if off_after:
            res["synth_off_detected"] += 1
        if on_before and not off_after:
            res["synth_on_preserved"] += 1
        if len(tiles) < 24:
            tiles.append(np.hstack([crop, removed]))
        res["details"].append({"idx": i, "on_before": on_before, "off_after": off_after,
                               "lamp_px": int((m > 0).sum())})
    n = max(1, res["tested"])
    out = {**{k: v for k, v in res.items() if k != "details"},
           "orig_on_rate": round(res["orig_on"] / n, 3),
           "synthetic_off_detect_rate": round(res["synth_off_detected"] / n, 3),
           "specificity_preserved": round(res["synth_on_preserved"] / max(1, res["orig_on"]), 3)}
    (ROOT / "results" / "rule_sensitivity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
    if tiles:
        h = 120
        pairs = []
        for x in tiles[:12]:
            a, b = x[:, :x.shape[1] // 2], x[:, x.shape[1] // 2:]
            a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
            b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
            w = max(a.shape[1], b.shape[1])
            pa = np.full((h, w, 3), 255, np.uint8); pa[:, :a.shape[1]] = a
            pb = np.full((h, w, 3), 255, np.uint8); pb[:, :b.shape[1]] = b
            pairs.append(np.hstack([pa, np.full((h, 4, 3), 255, np.uint8), pb]))
        W = max(p.shape[1] for p in pairs)
        pairs = [np.pad(p, ((0, 0), (0, W - p.shape[1]), (0, 0)), constant_values=255) for p in pairs]
        cv2.imencode(".jpg", np.vstack(pairs), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(
            str(AUD / "sensitivity_sheet.jpg"))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
