"""픽셀 개수 문턱(k) 민감도 실험.

이 밤 회차(runs_audit 2개) 실제 야간 CCTV에서
규칙 F(초기 문턱) / G(재보정) 각각에 대해 근거 픽셀 개수 문턱을
1, 2, 3, 5, 8로 바꿔 점등 근거율과 빈 영역 오발률을 비교한다.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
RUNS = [ROOT / "runs_audit" / "20261206_2221" / "frames",
        ROOT / "runs_audit" / "20261206_2159" / "frames"]
KS = [1, 2, 3, 5, 8]


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def ev_mask(c, red):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    s = v - bgr.min(axis=2)
    white = ((v >= 190) & (s >= 40)) | (v >= 235)
    if red:
        return white | ((r >= 130) & ((r - np.maximum(g, b)) >= 20))
    return white | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def count(img, box, bg, red, lc=True):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return 0
    ev = ev_mask(c, red)
    ev[: int(c.shape[0] * 0.45)] = False
    if lc:
        g = c.max(axis=2).astype(np.float32)
        base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
        keep = (g - base) >= 22
        if bg is not None:
            keep &= bg[y1:y2, x1:x2].max(axis=2) < 150
        ev &= keep
    return int(ev.sum())


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


det = YOLO("yolov8n.pt")
veh = {"F": [], "G": []}      # 차량별 근거 픽셀 개수
negc = {"F": [], "G": []}     # 빈 영역별 근거 픽셀 개수
rng = random.Random(31)
img_n = 0

for run in RUNS:
    if not run.exists():
        continue
    for cam in sorted(p for p in run.iterdir() if p.is_dir()):
        fl = sorted(cam.glob("f_*.png"))
        if len(fl) < 3:
            continue
        imgs = [read(f) for f in fl]
        imgs = [im for im in imgs if im is not None]
        if len(imgs) < 3:
            continue
        bg = np.median(np.stack(imgs).astype(np.float32), axis=0)
        H0, W0 = imgs[0].shape[:2]
        fixed = []
        for _ in range(6):
            w = rng.randint(16, 44)
            h = rng.randint(12, 32)
            fixed.append([rng.randint(0, max(1, W0 - w - 1)),
                          rng.randint(int(H0 * 0.5), max(int(H0 * 0.5) + 1, H0 - h - 1)), w, h])
        for im in imgs:
            r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
            boxes = []
            for b in r.boxes.xyxy:
                bx = [float(v) for v in b]
                if bx[2] - bx[0] < 14 or bx[3] - bx[1] < 10:
                    continue
                boxes.append(bx)
                veh["F"].append(count(im, bx, bg, red=False))
                veh["G"].append(count(im, bx, bg, red=True))
            for (fx, fy, fw, fh) in fixed:
                pb = [fx, fy, fx + fw, fy + fh]
                if any(iou(pb, o) > 0 for o in boxes):
                    continue
                negc["F"].append(count(im, pb, bg, red=False))
                negc["G"].append(count(im, pb, bg, red=True))
            img_n += 1

out = {"frames": img_n,
       "veh_n": len(veh["F"]), "neg_n": len(negc["F"]), "ks": KS, "rows": []}
for k in KS:
    row = {"k": k}
    for tag in ("F", "G"):
        v = np.array(veh[tag])
        n = np.array(negc[tag])
        row[tag] = {"recall": round(float((v >= k).mean()), 3),
                    "neg_fire": round(float((n >= k).mean()), 4),
                    "neg_fire_n": int((n >= k).sum())}
    out["rows"].append(row)

RES.mkdir(exist_ok=True)
(RES / "k_sweep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("frames", img_n, "veh", out["veh_n"], "neg", out["neg_n"])
for r in out["rows"]:
    print(f"k={r['k']}  F recall {r['F']['recall']:.3f} fire {r['F']['neg_fire']:.4f} "
          f"({r['F']['neg_fire_n']})   G recall {r['G']['recall']:.3f} fire {r['G']['neg_fire']:.4f} "
          f"({r['G']['neg_fire_n']})")
