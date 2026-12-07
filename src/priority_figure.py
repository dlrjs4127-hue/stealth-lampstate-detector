"""우선순위 상위 검출 시각화 (E65) — fig15

결과: report/figs/fig15_priority.png (상위 8건 크롭 + 위험도·합의·폭)
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lamp_features as L

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
OUT = ROOT / "report" / "figs" / "fig15_priority.png"


def main():
    rows = list(csv.DictReader((RES / "priority_queue.csv").open(encoding="utf-8-sig")))[:8]
    cell, pad = 170, 8
    canvas = np.full((2 * (cell + 34) + pad, 4 * (cell + pad) + pad, 3), 255, np.uint8)
    for i, r in enumerate(rows):
        img = L.read_image(ROOT / "runs_audit" / "20261206_2221" / r["crop"])
        if img is None:
            continue
        vis = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_NEAREST)
        rr, cc = divmod(i, 4)
        y0 = pad + rr * (cell + 34) + 26
        x0 = pad + cc * (cell + pad)
        canvas[y0:y0 + cell, x0:x0 + cell] = vis
        t1 = f"#{i+1} risk {float(r['risk']):.0f}"
        t2 = f"w{int(float(r['width']))}px {r['votes_on']}/{r['votes_total']}"
        cv2.putText(canvas, t1, (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
        cv2.putText(canvas, t2, (x0, y0 - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", canvas)[1].tofile(str(OUT))
    print("saved", OUT, canvas.shape)


if __name__ == "__main__":
    main()
