"""등화 지도 — 카메라 × 시간대별 점등률 + 저점 이상 탐지

미점등을 '절대 판정'이 아니라 '같은 카메라·시간대의 기준선 대비 저점'으로 찾는 접근.
양성 표본이 0이어도 쓸 수 있고, 새 데이터가 필요 없다.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
FIG = ROOT / "report" / "figs"
SRC = Path(r"D:\Cache\its_night")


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
rounds = sorted([p for p in SRC.iterdir() if p.is_dir()])
cam_dirs = defaultdict(list)
for rd in rounds:
    for c in rd.iterdir():
        if c.is_dir():
            cam_dirs[c.name].append((rd.name, c))

# 카메라별 정적 배경(회차 넘나든 표본)
bg_of = {}
for name, pairs in cam_dirs.items():
    pics = []
    for _, d in pairs[::4]:
        for f in sorted(d.glob("frame_*.png"))[:1]:
            im = read(f)
            if im is not None:
                pics.append(im)
        if len(pics) >= 40:
            break
    if pics:
        bg_of[name] = np.median(np.stack(pics).astype(np.float32), axis=0)
print("bg", len(bg_of), flush=True)

cells = defaultdict(lambda: {"veh": 0, "hit": 0})
per_round = []
for rd in rounds:
    hh = rd.name.split("_")[-1][:2] if "_" in rd.name else "--"
    for cam in sorted(c for c in rd.iterdir() if c.is_dir()):
        bg = bg_of.get(cam.name)
        rv = rh = 0
        for f in sorted(cam.glob("frame_*.png"))[:2]:
            im = read(f)
            if im is None:
                continue
            r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
            for b in r.boxes.xyxy:
                bx = [float(v) for v in b]
                if bx[2] - bx[0] < 14 or bx[3] - bx[1] < 10:
                    continue
                rv += 1
                rh += int(count_F(im, bx, bg) >= 3)
        if rv:
            c = cells[(cam.name, hh)]
            c["veh"] += rv
            c["hit"] += rh
            per_round.append({"round": rd.name, "cam": cam.name, "hour": hh, "veh": rv, "hit": rh})
    if len(per_round) % 200 == 0:
        print("progress", len(per_round), flush=True)

rows = []
for (cam, hh), v in sorted(cells.items()):
    if v["veh"] >= 8:
        rows.append({"cam": cam, "hour": hh, "veh": v["veh"], "rate": round(v["hit"] / v["veh"], 3)})

by_cam = defaultdict(list)
for r in rows:
    by_cam[r["cam"]].append(r)
flags = []
for cam, rs in by_cam.items():
    base = sum(x["veh"] * x["rate"] for x in rs) / max(1, sum(x["veh"] for x in rs))
    for x in rs:
        if base >= 0.5 and x["rate"] <= base - 0.25:
            flags.append({"cam": cam, "hour": x["hour"], "rate": x["rate"], "cam_base": round(base, 3), "veh": x["veh"]})

out = {"cells": rows, "low_cells": sorted(flags, key=lambda z: z["rate"]),
       "n_cells": len(rows), "n_low": len(flags)}
(RES / "lamp_map.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("cells", len(rows), "low", len(flags))
for f in flags[:8]:
    print(f)
