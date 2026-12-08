"""1080p 고정 CCTV 야간 밀집 프레임 실험

표본: YTN 실시간 교통 CCTV 중계(VOD)의 한국도로공사 경부선 서초 화면 1080p,
      시각 6지점 × 0.2초 간격 5프레임 = 30장.
측정: ① 차량 상자 폭·근거 픽셀 규모(720x480 ITS와 비교) ② 단일 vs 3·5프레임 다수결
      ③ 빈 도로 오발 감소
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
SRC = Path(r"D:\Cache\yt_cctv_night")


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


def count(img, box, bg, red):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return 0
    ev = ev_mask(c, red)
    ev[: int(c.shape[0] * 0.45)] = False
    g = c.max(axis=2).astype(np.float32)
    base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
    keep = (g - base) >= 22
    if bg is not None:
        keep &= bg[y1:y2, x1:x2].max(axis=2) < 150
    return int((ev & keep).sum())


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


from ultralytics import YOLO  # noqa: E402

det = YOLO("yolov8n.pt")
files = sorted(SRC.glob("g*.jpg"))
groups = {}
for f in files:
    groups.setdefault(f.name.split("_")[0], []).append(f)
imgs_all = [read(f) for f in files]
imgs_all = [im for im in imgs_all if im is not None]
bg = np.median(np.stack(imgs_all).astype(np.float32), axis=0)
print("frames", len(imgs_all), "size", imgs_all[0].shape[:2], flush=True)

widths, ev_single = [], []
single, conf3, conf5 = {"F": [0, 0], "G": [0, 0]}, {"F": [0, 0], "G": [0, 0]}, {"F": [0, 0], "G": [0, 0]}
neg_single, neg_conf3, neg_conf5 = {"F": [0, 0], "G": [0, 0]}, {"F": [0, 0], "G": [0, 0]}, {"F": [0, 0], "G": [0, 0]}
H, W = imgs_all[0].shape[:2]
rng = np.random.default_rng(3)
# 고정 음성 좌표(모든 그룹 공통)
fixed = []
for _ in range(8):
    w = int(rng.integers(20, 60)); h = int(rng.integers(14, 40))
    fixed.append([int(rng.integers(0, max(1, W - w - 1))), int(rng.integers(int(H * 0.55), max(int(H * 0.55) + 1, H - h - 1))), w, h])

for gname, fl in sorted(groups.items()):
    frames = []
    for f in fl:
        im = read(f)
        if im is None:
            continue
        r = det.predict(im, imgsz=1280, conf=0.3, classes=[2, 5, 7], verbose=False)[0]
        boxes, sc = [], {"F": [], "G": []}
        for b in r.boxes.xyxy:
            bx = [float(v) for v in b]
            w = bx[2] - bx[0]
            if w < 24 or bx[3] - bx[1] < 16:
                continue
            boxes.append(bx)
            widths.append(w)
            fv = count(im, bx, bg, red=False)
            gv = count(im, bx, bg, red=True)
            sc["F"].append(fv)
            sc["G"].append(gv)
            ev_single.append(gv)
            for k, v in (("F", fv), ("G", gv)):
                single[k][0] += int(v >= 3); single[k][1] += 1
        negs = []
        for (fx, fy, fw, fh) in fixed:
            pb = [fx, fy, fx + fw, fy + fh]
            if any(iou(pb, o) > 0 for o in boxes):
                continue
            nf = count(im, pb, bg, red=False)
            ng = count(im, pb, bg, red=True)
            negs.append((pb, nf, ng))
            for k, v in (("F", nf), ("G", ng)):
                neg_single[k][0] += int(v >= 3); neg_single[k][1] += 1
        frames.append({"boxes": boxes, "sc": sc, "neg": negs})
    if len(frames) < 5:
        continue
    mid = frames[2]
    for k in ("F", "G"):
        for bi, b in enumerate(mid["boxes"]):
            votes = int(mid["sc"][k][bi] >= 3)
            matched = 0
            for j in (1, 3):
                for bj, b2 in enumerate(frames[j]["boxes"]):
                    if iou(b, b2) > 0.3:
                        matched += 1; votes += int(frames[j]["sc"][k][bj] >= 3)
            if matched:
                conf3[k][0] += int(votes >= 2); conf3[k][1] += 1
            votes5 = int(mid["sc"][k][bi] >= 3)
            m5 = 0
            for j in (0, 1, 3, 4):
                for bj, b2 in enumerate(frames[j]["boxes"]):
                    if iou(b, b2) > 0.3:
                        m5 += 1; votes5 += int(frames[j]["sc"][k][bj] >= 3)
            if m5 >= 2:
                conf5[k][0] += int(votes5 >= 3); conf5[k][1] += 1
        # 음성: 같은 고정 좌표의 3·5프레임 다수결
        for ii, (pb, nf, ng) in enumerate(mid["neg"]):
            key = ("F", nf, 0) if k == "F" else ("G", ng, 0)
            v3 = int(key[1] >= 3); m3 = 0
            v5 = int(key[1] >= 3); m5 = 0
            for j in (1, 3):
                for (pb2, nf2, ng2) in frames[j]["neg"]:
                    if iou(pb, pb2) > 0.3:
                        m3 += 1; v3 += int((nf2 if k == "F" else ng2) >= 3)
            for j in (0, 1, 3, 4):
                for (pb2, nf2, ng2) in frames[j]["neg"]:
                    if iou(pb, pb2) > 0.3:
                        m5 += 1; v5 += int((nf2 if k == "F" else ng2) >= 3)
            if m3:
                neg_conf3[k][0] += int(v3 >= 2); neg_conf3[k][1] += 1
            if m5 >= 2:
                neg_conf5[k][0] += int(v5 >= 3); neg_conf5[k][1] += 1


def r(d, k):
    return round(d[k][0] / max(1, d[k][1]), 3)


out = {
    "frames": len(imgs_all), "size": [W, H],
    "box_w": {"median": float(np.median(widths)) if widths else None, "n": len(widths),
              "p25": float(np.percentile(widths, 25)) if widths else None,
              "p75": float(np.percentile(widths, 75)) if widths else None},
    "evidence_px_median_G": float(np.median(ev_single)) if ev_single else None,
    "single": {k: {"rate": r(single, k), "n": single[k][1]} for k in ("F", "G")},
    "conf3": {k: {"rate": r(conf3, k), "n": conf3[k][1]} for k in ("F", "G")},
    "conf5": {k: {"rate": r(conf5, k), "n": conf5[k][1]} for k in ("F", "G")},
    "neg_single": {k: {"rate": r(neg_single, k), "n": neg_single[k][1]} for k in ("F", "G")},
    "neg_conf3": {k: {"rate": r(neg_conf3, k), "n": neg_conf3[k][1]} for k in ("F", "G")},
    "neg_conf5": {k: {"rate": r(neg_conf5, k), "n": neg_conf5[k][1]} for k in ("F", "G")},
}
RES.mkdir(exist_ok=True)
(RES / "cctv1080_temporal.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
