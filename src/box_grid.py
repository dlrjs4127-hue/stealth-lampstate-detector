"""상자 확장 스윕 — 미검출 원인이 '상자'인지 직접 시험

각 검출 상자를 하단 중심 기준으로 k배 확장한 뒤 같은 규칙 F를 적용한다.
확장이 회복을 만들면 상자(램프가 상자 밖/하단 밴드 밖)가 원인이고,
회복이 없으면 원인은 상자가 아니라 노출·가림·문턱이다.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
SRC = Path(r"D:\Cache\its_frames_1210")
KS = [1.0, 1.1, 1.2, 1.35, 1.5]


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


def expand(box, k):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    w = (x2 - x1) * k
    h = (y2 - y1) * k
    nx1 = cx - w / 2.0
    nx2 = cx + w / 2.0
    ny2 = y2 + (h - (y2 - y1)) * 0.6   # 확장분의 60%를 아래로(차체 하단·램프 방향)
    ny1 = ny2 - h
    return [nx1, ny1, nx2, ny2]


from ultralytics import YOLO  # noqa: E402

det = YOLO("yolov8n.pt")
cams = sorted(p for p in SRC.iterdir() if p.is_dir())
res = {k: {"veh": 0, "hit": 0} for k in KS}
neg = {k: {"n": 0, "fire": 0} for k in KS}
rng = np.random.default_rng(5)

for cam in cams:
    fl = sorted(cam.glob("f_*.png"))
    if not fl:
        continue
    imgs = [read(f) for f in fl]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        continue
    bg = np.median(np.stack(imgs).astype(np.float32), axis=0)
    for im in imgs:
        r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
        boxes = [[float(v) for v in b] for b in r.boxes.xyxy]
        boxes = [b for b in boxes if b[2] - b[0] >= 14 and b[3] - b[1] >= 10]
        for b in boxes:
            for k in KS:
                eb = expand(b, k)
                res[k]["veh"] += 1
                res[k]["hit"] += int(count_F(im, eb, bg) >= 3)
        for k in KS:
            for _ in range(2):
                w = rng.integers(16, 45)
                h = rng.integers(12, 32)
                x = rng.integers(0, max(1, im.shape[1] - w - 1))
                y = rng.integers(int(im.shape[0] * 0.5), max(int(im.shape[0] * 0.5) + 1, im.shape[0] - h - 1))
                pb = [float(x), float(y), float(x + w), float(y + h)]
                if any(max(0, min(pb[2], o[2]) - max(pb[0], o[0])) * max(0, min(pb[3], o[3]) - max(pb[1], o[1])) > 0 for o in boxes):
                    continue
                neg[k]["n"] += 1
                neg[k]["fire"] += int(count_F(im, pb, bg) >= 3)

out = {"ks": KS,
       "evidence_rate": {k: round(res[k]["hit"] / max(1, res[k]["veh"]), 3) for k in KS},
       "veh_n": res[KS[0]]["veh"],
       "neg_fire_rate": {k: round(neg[k]["fire"] / max(1, neg[k]["n"]), 3) for k in KS},
       "neg_n": neg[KS[0]]["n"]}
RES.mkdir(exist_ok=True)
(RES / "box_grid.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
