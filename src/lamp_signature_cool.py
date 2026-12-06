"""색온도 기반 전조등 판별 (E51)

관찰: 흰 차체의 반사광(가로등 아래 주황빛)과 전조등(청백색)은 밝기로 구분되지 않는다.
      그러나 색온도는 다르다 — 전조등은 B ≥ R에 가까운 청백색, 나트륨 가로등 반사는 R > B.
서명
  red_lamp   : R − max(G,B) ≥ 40, R ≥ 110, S ≥ 110
  white_lamp : V ≥ 240, S ≤ 40, B ≥ 0.92·R (청백색), 채움률 ≥ 0.45, 면적 1~1.5%
평가: 실제 ITS 라벨 81건(ON 47 / OFF 2 / UNK 32)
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


def signature(crop):
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    area = h * w
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2].astype(np.int16), hsv[:, :, 1].astype(np.int16)
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]

    red = ((r - np.maximum(g, b)) >= 40) & (r >= 110) & (s >= 110)
    cool = (v >= 240) & (s <= 40) & (b.astype(np.float32) >= 0.92 * r)

    def comp(mask, amin, amax, need_fill):
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8) * 255, 8)
        best = 0
        for k in range(1, n):
            a = int(st[k, cv2.CC_STAT_AREA])
            if a < amin or a > amax:
                continue
            bw = max(1, int(st[k, cv2.CC_STAT_WIDTH])); bh = max(1, int(st[k, cv2.CC_STAT_HEIGHT]))
            if a / float(bw * bh) < need_fill:
                continue
            best = max(best, a)
        return best

    ra = comp(red, 2, max(8, int(0.02 * area)), 0.0)
    wa = comp(cool, 1, max(6, int(0.015 * area)), 0.45)
    return {"red_area": ra, "cool_area": wa, "has_lamp": bool(ra >= 2 or wa >= 1)}


def main():
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    data = []
    for r in rows:
        i = int(r["idx"]); human = HUMAN.get(i)
        if human is None:
            continue
        img = L.read_image(AUD / r["crop"])
        f = signature(img)
        if f is None:
            continue
        data.append({"idx": i, "w": int(r["width"]), "human": human, **f})
    on = [d for d in data if d["human"] == "ON"]
    off = [d for d in data if d["human"] == "OFF"]
    unk = [d for d in data if d["human"] == "UNK"]
    out = {"n": len(data),
           "on_recall": round(sum(1 for d in on if d["has_lamp"]) / max(1, len(on)), 3),
           "off_lamp_rate": round(sum(1 for d in off if d["has_lamp"]) / max(1, len(off)), 3),
           "unk_lamp_rate": round(sum(1 for d in unk if d["has_lamp"]) / max(1, len(unk)), 3),
           "off_details": off, "by_size": {}}
    for bb, lo, hi in (("big", 60, 999), ("mid", 45, 60), ("small", 0, 45)):
        sel = [d for d in data if lo <= d["w"] < hi]
        o = [d for d in sel if d["human"] == "ON"]
        out["by_size"][bb] = {"on_n": len(o),
                              "on_recall": round(sum(1 for d in o if d["has_lamp"]) / max(1, len(o)), 3)}
    (ROOT / "results" / "lamp_signature_cool.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                               encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
