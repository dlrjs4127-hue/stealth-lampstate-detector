"""그림: 램프 검출기 예측 예시 (E63)

ON 8쌍 + OFF 8쌍 test 크롭에 예측 박스를 그려 한 장으로 만든다.
출력: report/figs/fig14_lampdet.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lamp_features as L
from final_pair_eval_io import load_pairs

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
OUT = ROOT / "report" / "figs" / "fig14_lampdet.png"


def main():
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "models" / "lamp_det.pt"))
    pairs = [p for p in load_pairs() if p["split"] == "test"][:8]
    cell, pad = 150, 6
    canvas = np.full((2 * (cell + 24) + pad * 3, 8 * (cell + pad) + pad, 3), 255, np.uint8)
    for j, p in enumerate(pairs):
        for i, key in enumerate(("on", "off")):
            img = L.read_image(p[key])
            if img is None:
                continue
            res = m.predict(img, imgsz=128, conf=0.25, verbose=False)[0]
            vis = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_NEAREST)
            sc = cell / max(img.shape[:2])
            for b in res.boxes:
                x1, y1, x2, y2 = [float(v) * sc for v in b.xyxy[0].tolist()]
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0) if i == 0 else (0, 0, 220), 2)
            y0 = pad + i * (cell + 24)
            x0 = pad + j * (cell + pad)
            canvas[y0 + 18:y0 + 18 + cell, x0:x0 + cell] = vis
            txt = ("ON " if i == 0 else "OFF ") + ("lamp O" if len(res.boxes) else "lamp X")
            cv2.putText(canvas, txt, (x0 + 2, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1)
    cv2.imwrite(str(OUT), canvas)
    print("saved", OUT, canvas.shape)


if __name__ == "__main__":
    main()
