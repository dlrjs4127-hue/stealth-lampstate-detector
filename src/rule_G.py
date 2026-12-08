"""최종 규칙 G 검증 — 후미등(적색) 문턱을 낮춘 규칙을 두 표본에서 확인

v1 : V>=190&S>=40 | V>=235 | R>=175 & Rd>=40
F  : v1 + 정적배경(<150) + 국소대비(>=22)
G  : F와 같은 구조, 문턱만 재보정 (V>=190&S>=40 | V>=235 | R>=130 & Rd>=20)
표본 A: 이전 캡처 3주치(회차당 1프레임, 튜닝 미사용)
표본 B: 짝 대조 합성(램프 제거 전/후)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
SRC = Path(r"D:\Cache\its_night")


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def ev_mask(c, red=True):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    s = v - bgr.min(axis=2)
    white = ((v >= 190) & (s >= 40)) | (v >= 235)
    if red:
        return white | ((r >= 130) & ((r - np.maximum(g, b)) >= 20))
    return white | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def count(img, box, bg, red, lc=True, static=True):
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
        if static and bg is not None:
            keep &= bg[y1:y2, x1:x2].max(axis=2) < 150
        ev &= keep
    return int(ev.sum())


from ultralytics import YOLO  # noqa: E402

det = YOLO("yolov8n.pt")

# ---------- 표본 A: 이전 캡처 ----------
rounds = sorted([p for p in SRC.iterdir() if p.is_dir()])
cam_rounds = {}
for rd in rounds:
    for c in rd.iterdir():
        if c.is_dir():
            cam_rounds.setdefault(c.name, []).append(c)
bg_of = {}
for name, dirs in cam_rounds.items():
    pics = []
    for d in dirs[::4]:
        f = sorted(d.glob("frame_*.png"))[:1]
        if f:
            im = read(f[0])
            if im is not None:
                pics.append(im)
        if len(pics) >= 40:
            break
    if pics:
        bg_of[name] = np.median(np.stack(pics).astype(np.float32), axis=0)

resA = {"v1": [0, 0], "F": [0, 0], "G": [0, 0]}
negA = {"F": [0, 0], "G": [0, 0]}
rng = random.Random(11)
img_n = 0
for rd in rounds:
    for cam in sorted(c for c in rd.iterdir() if c.is_dir()):
        fl = sorted(cam.glob("frame_*.png"))[:1]
        if not fl:
            continue
        im = read(fl[0])
        if im is None:
            continue
        img_n += 1
        bg = bg_of.get(cam.name)
        r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
        boxes = [[float(v) for v in b] for b in r.boxes.xyxy]
        boxes = [b for b in boxes if b[2] - b[0] >= 14 and b[3] - b[1] >= 10]
        for b in boxes:
            resA["v1"][0] += int(count(im, b, bg, red=False, lc=False) >= 3)
            resA["F"][0] += int(count(im, b, bg, red=False) >= 3)
            resA["G"][0] += int(count(im, b, bg, red=True) >= 3)
            for k in ("v1", "F", "G"):
                resA[k][1] += 1
        for _ in range(2):
            w = rng.randint(16, 44); h = rng.randint(12, 32)
            x = rng.randint(0, max(1, im.shape[1] - w - 1))
            y = rng.randint(int(im.shape[0] * 0.5), max(int(im.shape[0] * 0.5) + 1, im.shape[0] - h - 1))
            pb = [x, y, x + w, y + h]
            if any(max(0, min(pb[2], o[2]) - max(pb[0], o[0])) * max(0, min(pb[3], o[3]) - max(pb[1], o[1])) > 0 for o in boxes):
                continue
            negA["F"][0] += int(count(im, pb, bg, red=False) >= 3)
            negA["G"][0] += int(count(im, pb, bg, red=True) >= 3)
            negA["F"][1] += 1
            negA["G"][1] += 1
    if img_n % 200 == 0:
        print("A progress", img_n, flush=True)

outA = {"images": img_n,
        "veh_n": resA["v1"][1],
        "v1": round(resA["v1"][0] / max(1, resA["v1"][1]), 3),
        "F": round(resA["F"][0] / max(1, resA["F"][1]), 3),
        "G": round(resA["G"][0] / max(1, resA["G"][1]), 3),
        "neg_n": negA["F"][1],
        "neg_fire_F": round(negA["F"][0] / max(1, negA["F"][1]), 3),
        "neg_fire_G": round(negA["G"][0] / max(1, negA["G"][1]), 3)}
print("A", outA, flush=True)

# ---------- 표본 B: 짝 대조 합성 ----------
fdir = Path(r"D:\Cache\its_frames_1210")
cams = sorted(p for p in fdir.iterdir() if p.is_dir() and any(p.glob("f_*.png")))
frames, bgsB = {}, {}
for c in cams:
    fl = sorted(c.glob("f_*.png"))
    frames[c.name] = fl
    smp = [read(f) for f in fl[:: max(1, len(fl) // 24)]]
    smp = [x for x in smp if x is not None]
    bgsB[c.name] = np.median(np.stack(smp).astype(np.float32), axis=0) if smp else None


def lamp_mask(c):
    bgr = c.astype(np.int16)
    v = bgr.max(axis=2)
    s = v - bgr.min(axis=2)
    m = (((v >= 165) & (s >= 30)) | (v >= 215)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), 1)


def paste(dst, patch, x, y, feather=2):
    h, w = patch.shape[:2]
    roi = dst[y:y + h, x:x + w].astype(np.float32)
    m = np.ones((h, w), np.float32)
    e = np.zeros((h, w), np.float32)
    cv2.ellipse(e, (w // 2, h // 2), (max(1, w // 2 - 1), max(1, h // 2 - 1)), 0, 0, 360, 1.0, -1)
    e = cv2.GaussianBlur(e, (2 * feather + 1, 2 * feather + 1), 0)
    m = np.clip(0.35 + 0.65 * e, 0, 1)[:, :, None]
    dst[y:y + h, x:x + w] = np.clip(roi * (1 - m) + patch.astype(np.float32) * m, 0, 255).astype(np.uint8)
    return dst


def shadow(dst, x, y, w, h):
    layer = dst.copy()
    cv2.ellipse(layer, (x + w // 2, y + h - 1), (max(2, int(w * 0.55)), max(1, int(h * 0.14))), 0, 0, 360, (0, 0, 0), -1)
    return cv2.addWeighted(layer, 0.35, dst, 0.65, 0)


rng2 = random.Random(23)
np.random.seed(23)
made = []
tries = 0
ATTEN = 0.55
while len(made) < 60 and tries < 900:
    tries += 1
    cam = rng2.choice(list(frames))
    fl = frames[cam]
    if len(fl) < 6:
        continue
    fa = rng2.choice(fl)
    ia = read(fa)
    if ia is None:
        continue
    r = det.predict(ia, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
    boxes = [[int(v) for v in b] for b in r.boxes.xyxy]
    boxes = [b for b in boxes if b[2] - b[0] >= 16 and b[3] - b[1] >= 11]
    if not boxes:
        continue
    x1, y1, x2, y2 = rng2.choice(boxes)
    w, h = x2 - x1, y2 - y1
    c = ia[y1:y2, x1:x2].copy()
    lm = lamp_mask(c)
    if lm.sum() < 4:
        continue
    body_off = cv2.inpaint(c, lm, 3, cv2.INPAINT_TELEA)
    body_off = np.clip(body_off.astype(np.float32) * ATTEN, 0, 255).astype(np.uint8)
    m3 = (lm > 0)[:, :, None]
    body_on = np.where(m3, c, np.clip(c.astype(np.float32) * ATTEN, 0, 255)).astype(np.uint8)
    fb = rng2.choice([f for f in fl if f != fa])
    ib = read(fb)
    if ib is None:
        continue
    r2 = det.predict(ib, imgsz=640, conf=0.3, classes=[2, 5, 7], verbose=False)[0]
    obs = [[int(v) for v in b] for b in r2.boxes.xyxy]
    y0 = int(ib.shape[0] * 0.52)
    for _ in range(25):
        px = rng2.randint(0, max(0, ib.shape[1] - w - 1))
        py = rng2.randint(y0, max(y0 + 1, ib.shape[0] - h - 1))
        pb = [px, py, px + w, py + h]
        if any(max(0, min(pb[2], o[2]) - max(pb[0], o[0])) * max(0, min(pb[3], o[3]) - max(pb[1], o[1])) > 20 for o in obs):
            continue
        base = shadow(ib.copy(), px, py, w, h)
        i_off = paste(base.copy(), body_off, px, py)
        i_on = paste(base.copy(), body_on, px, py)
        nz = np.random.normal(0, 2.2, i_off.shape)
        made.append({"box": pb, "off": np.clip(i_off + nz, 0, 255).astype(np.uint8),
                     "on": np.clip(i_on + nz, 0, 255).astype(np.uint8), "bg": bgsB.get(cam)})
        break

outB = {}
for name, red in (("F", False), ("G", True)):
    off_none = sum(1 for m in made if count(m["off"], m["box"], m["bg"], red=red) < 3)
    on_hit = sum(1 for m in made if count(m["on"], m["box"], m["bg"], red=red) >= 3)
    outB[name] = {"n": len(made), "off_recall": round(off_none / max(1, len(made)), 3),
                  "on_recall": round(on_hit / max(1, len(made)), 3)}
print("B", outB, flush=True)

RES.mkdir(exist_ok=True)
(RES / "rule_G.json").write_text(json.dumps({"A_prev_captures": outA, "B_paired_synthetic": outB}, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved")
