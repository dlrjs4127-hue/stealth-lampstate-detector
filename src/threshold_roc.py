"""문턱 재보정 — 전조등(백색·포화)과 후미등(적색)을 분리한 ROC

기존 규칙은 전조등 기준 문턱(V>=190&S>=40, V>=235, R>=175&Rd>=40)이다.
후미등만 켜진 차(멀어지는 차)는 이 문턱을 못 넘는다는 가설을 세우고,
백색/적색 문턱을 각각 낮춰가며 재현율과 빈 영역 오발률을 동시에 잰다.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
SRC = Path(r"D:\Cache\its_frames_1210")


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def feats(img, box, bg):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return None
    h = c.shape[0]
    c = c[int(h * 0.45):]          # 하단 45% 밴드
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    s = v - bgr.min(axis=2)
    rd = r - np.maximum(g, b)
    gmax = v.astype(np.float32)
    base = cv2.medianBlur(v.astype(np.uint8), 7).astype(np.float32)
    lc = (gmax - base) >= 22
    bgv = bg[y1:y2, x1:x2].max(axis=2)[int(h * 0.45):] if bg is not None else np.zeros_like(v)
    static = bgv >= 150
    ok = lc & (~static)
    return {"v": v[ok], "s": s[ok], "rd": rd[ok]}


from ultralytics import YOLO  # noqa: E402

det = YOLO("yolov8n.pt")
veh, neg = [], []
rng = np.random.default_rng(7)
for cam in sorted(p for p in SRC.iterdir() if p.is_dir()):
    imgs = [read(f) for f in sorted(cam.glob("f_*.png"))]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        continue
    bg = np.median(np.stack(imgs).astype(np.float32), axis=0)
    for im in imgs:
        r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
        boxes = [[float(v) for v in b] for b in r.boxes.xyxy]
        boxes = [b for b in boxes if b[2] - b[0] >= 14 and b[3] - b[1] >= 10]
        for b in boxes:
            f = feats(im, b, bg)
            if f is not None:
                veh.append(f)
        for _ in range(2):
            w = int(rng.integers(16, 45)); h = int(rng.integers(12, 32))
            x = int(rng.integers(0, max(1, im.shape[1] - w - 1)))
            y = int(rng.integers(int(im.shape[0] * 0.5), max(int(im.shape[0] * 0.5) + 1, im.shape[0] - h - 1)))
            pb = [x, y, x + w, y + h]
            if any(max(0, min(pb[2], o[2]) - max(pb[0], o[0])) * max(0, min(pb[3], o[3]) - max(pb[1], o[1])) > 0 for o in boxes):
                continue
            f = feats(im, pb, bg)
            if f is not None:
                neg.append(f)
print("veh", len(veh), "neg", len(neg), flush=True)


def score(f, T1, T2, T3, T4):
    white = ((f["v"] >= T1) & (f["s"] >= 40)) | (f["v"] >= T2)
    red = (f["v"] >= T3) & (f["rd"] >= T4)
    return int(white.sum() + red.sum())


def evaluate(T1, T2, T3, T4, k=3):
    hit = sum(1 for f in veh if score(f, T1, T2, T3, T4) >= k)
    fire = sum(1 for f in neg if score(f, T1, T2, T3, T4) >= k)
    return hit / max(1, len(veh)), fire / max(1, len(neg))


grid = []
for T1, T2, T3, T4 in itertools.product((150, 170, 190), (200, 215, 235), (130, 150, 175), (20, 30, 40)):
    rec, fire = evaluate(T1, T2, T3, T4)
    grid.append({"T1": T1, "T2": T2, "T3": T3, "T4": T4, "recall": round(rec, 3), "fire": round(fire, 3)})

base = [g for g in grid if (g["T1"], g["T2"], g["T3"], g["T4"]) == (190, 235, 175, 40)][0]
best = sorted(grid, key=lambda g: (-(g["recall"] - 2 * g["fire"])))[:8]
out = {"veh_n": len(veh), "neg_n": len(neg), "current_rule": base, "top": best,
       "all": grid}
RES.mkdir(exist_ok=True)
(RES / "threshold_roc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("current", base)
for g in best:
    print(g)
