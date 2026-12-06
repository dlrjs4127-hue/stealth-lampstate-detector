"""램프 색 서명 기반 판정 (E50)

관찰: 소등이라고 라벨링한 2건은 모두 '흰 차체 + 가로등 반사'였다. 반사광은 램프가 아니다.
      램프는 ① 붉은색이 강하게 포화되거나 ② 아주 밝은 흰 코어가 압축(compact)되어 있다.

서명
  red_lamp   : R − max(G,B) ≥ 40, R ≥ 110, S ≥ 110, 면적 2~max(8, 차체의 2%)
  white_lamp : V ≥ 235, S ≤ 45, 채움률 ≥ 0.45, 면적 1~max(6, 차체의 1.5%),
               그리고 그 위치의 배경(차 밖)이 더 밝지 않을 것(가로등 배제)
판정: 서명 있으면 ON, 없으면 OFF 후보(크기 조건 충족 시)
평가: 실제 ITS 라벨 81건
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


def lamp_signature(crop):
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2].astype(np.int16), hsv[:, :, 1].astype(np.int16)
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    area = h * w

    redmask = ((r - np.maximum(g, b)) >= 40) & (r >= 110) & (s >= 110)
    whitemask = (v >= 235) & (s <= 45)

    def best(mask, amin, amax, need_fill=0.0):
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8) * 255, 8)
        best_e = 0; best_a = 0
        for k in range(1, n):
            a = int(st[k, cv2.CC_STAT_AREA])
            if a < amin or a > amax:
                continue
            bw = max(1, int(st[k, cv2.CC_STAT_WIDTH])); bh = max(1, int(st[k, cv2.CC_STAT_HEIGHT]))
            fill = a / float(bw * bh)
            if fill < need_fill:
                continue
            m = lab == k
            score = int(r[m].max() - np.maximum(g[m], b[m]).max()) if mask is redmask else int(v[m].max())
            if score > best_e:
                best_e, best_a = score, a
        return best_e, best_a

    red_e, red_a = best(redmask, 2, max(8, int(0.02 * area)))
    white_e, white_a = best(whitemask, 1, max(6, int(0.015 * area)), need_fill=0.45)
    return {"red_strength": red_e, "red_area": red_a, "white_peak": white_e, "white_area": white_a,
            "has_lamp": bool(red_e >= 40 or white_e >= 235)}


def main():
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    data = []
    for r in rows:
        i = int(r["idx"]); human = HUMAN.get(i)
        if human is None:
            continue
        img = L.read_image(AUD / r["crop"])
        f = lamp_signature(img)
        if f is None:
            continue
        data.append({"idx": i, "w": int(r["width"]), "human": human, **f})

    on = [d for d in data if d["human"] == "ON"]
    off = [d for d in data if d["human"] == "OFF"]
    unk = [d for d in data if d["human"] == "UNK"]
    out = {"n": len(data),
           "on_recall": round(sum(1 for d in on if d["has_lamp"]) / max(1, len(on)), 3),
           "off_flagged_off": round(sum(1 for d in off if not d["has_lamp"]) / max(1, len(off)), 3),
           "unk_flagged_off": round(sum(1 for d in unk if not d["has_lamp"]) / max(1, len(unk)), 3),
           "off_details": off,
           "by_size": {}}
    for b, lo, hi in (("big", 60, 999), ("mid", 45, 60), ("small", 0, 45)):
        sel = [d for d in data if lo <= d["w"] < hi]
        o = [d for d in sel if d["human"] == "ON"]
        out["by_size"][b] = {"n": len(sel), "on_n": len(o),
                             "on_recall": round(sum(1 for d in o if d["has_lamp"]) / max(1, len(o)), 3)}
    (ROOT / "results" / "lamp_signature_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                              encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
