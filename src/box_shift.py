"""상자 '정렬' 시험 — 크기가 아니라 위치(평행이동)가 원인인가

각 검출 상자를 ±20% 평행이동(3x3=9가지)하고 근거 픽셀을 재서,
0-shift 대비 최댓값이 얼마나 커지는지(오라클 상한)를 본다.
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
SRC = Path(r"D:\Cache\its_frames_1210")


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def evidence(c):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    return (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def count_F(img, box, bg):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    c = img[y1:y2, x1:x2]
    if c.size == 0 or bg is None:
        return 0
    ev = evidence(c)
    ev[: int(c.shape[0] * 0.45)] = False
    g = c.max(axis=2).astype(np.float32)
    base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
    bgv = bg[y1:y2, x1:x2].max(axis=2)
    return int((ev & ((g - base) >= 22) & (bgv < 150)).sum())


from ultralytics import YOLO  # noqa: E402

det = YOLO("yolov8n.pt")
hits0 = hits_best = n = 0
for cam in sorted(p for p in SRC.iterdir() if p.is_dir()):
    imgs = [read(f) for f in sorted(cam.glob("f_*.png"))]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        continue
    bg = np.median(np.stack(imgs).astype(np.float32), axis=0)
    for im in imgs:
        r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
        for b in r.boxes.xyxy:
            x1, y1, x2, y2 = [float(v) for v in b]
            w, h = x2 - x1, y2 - y1
            if w < 14 or h < 10:
                continue
            n += 1
            base = count_F(im, [x1, y1, x2, y2], bg)
            best = base
            for fx in (-0.2, 0.0, 0.2):
                for fy in (-0.2, 0.0, 0.2):
                    if fx == 0 and fy == 0:
                        continue
                    best = max(best, count_F(im, [x1 + fx * w, y1 + fy * h, x2 + fx * w, y2 + fy * h], bg))
            hits0 += int(base >= 3)
            hits_best += int(best >= 3)

out = {"veh": n, "evidence_rate_0shift": round(hits0 / max(1, n), 3),
       "evidence_rate_best_of_9": round(hits_best / max(1, n), 3)}
RES.mkdir(exist_ok=True)
(RES / "box_shift.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False))
