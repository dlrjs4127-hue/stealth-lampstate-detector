"""램프 후보 픽셀의 색(hue/saturation)을 차체 색과 비교하는 조건을 추가했을 때의 효과.

비교군
  G       : 현재 최종 규칙(색 문턱 재보정, 밝기 대비 사용)
  G_chroma: G + 후보 픽셀이 차체 색과 색상/채도로 구분될 것

측정
  1) 실제 야간 527장: 차량 1,661대 점등 근거율, 빈 영역 3,006곳 오발률
  2) 합성 짝 60쌍(램프만 제거/유지): 미점등 재현율, 점등 재현율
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
FRAMES_DIR = Path(r"D:\Cache\its_frames_1210")
K3 = 3


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def ev_mask(c):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    s = v - bgr.min(axis=2)
    white = ((v >= 190) & (s >= 40)) | (v >= 235)
    red = (r >= 130) & ((r - np.maximum(g, b)) >= 20)
    return white | red


def circular_median(h):
    ang = h.astype(np.float32) * (np.pi / 90.0)   # 0..179 -> 0..2pi
    s = np.sin(ang).mean()
    c = np.cos(ang).mean()
    a = np.arctan2(s, c)
    if a < 0:
        a += 2 * np.pi
    return a * 90.0 / np.pi


def evidence(img, box, bg, chroma=False):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return 0
    band = np.zeros(c.shape[:2], bool)
    band[int(c.shape[0] * 0.45):, :] = True
    ev = ev_mask(c) & band
    g = c.max(axis=2).astype(np.float32)
    base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
    keep = (g - base) >= 22
    if bg is not None:
        keep &= bg[y1:y2, x1:x2].max(axis=2) < 150
    ev &= keep
    if not chroma:
        return int(ev.sum())
    if ev.sum() == 0:
        return 0
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    body = band & (~ev) & (V >= 25)
    if body.sum() < 20:
        return int(ev.sum())
    bh = circular_median(H[body])
    bs = float(np.median(S[body]))
    ch, cs, cv_ = H[ev], S[ev], V[ev]
    d = np.abs(ch.astype(np.float32) - bh)
    d = np.minimum(d, 180 - d)
    white_lamp = (cs < 45) & (cv_ >= 200)
    red_lamp = (d >= 40) & (cs >= 80) & (cs.astype(np.float32) - bs >= 30)
    return int((white_lamp | red_lamp).sum())


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


det = YOLO("yolov8n.pt")

# ---------------- 1) 실제 야간 ----------------
hit = {"G": 0, "Gc": 0}
tot = 0
fire = {"G": 0, "Gc": 0}
neg_n = 0
rng = random.Random(31)
frames_seen = 0
for run in RUNS:
    if not run.exists():
        continue
    for cam in sorted(p for p in run.iterdir() if p.is_dir()):
        fl = sorted(cam.glob("f_*.png"))
        if len(fl) < 3:
            continue
        imgs = [im for im in (read(f) for f in fl) if im is not None]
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
            frames_seen += 1
            r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
            boxes = []
            for b in r.boxes.xyxy:
                bx = [float(v) for v in b]
                if bx[2] - bx[0] < 14 or bx[3] - bx[1] < 10:
                    continue
                boxes.append(bx)
                tot += 1
                hit["G"] += int(evidence(im, bx, bg) >= K3)
                hit["Gc"] += int(evidence(im, bx, bg, chroma=True) >= K3)
            for (fx, fy, fw, fh) in fixed:
                pb = [fx, fy, fx + fw, fy + fh]
                if any(iou(pb, o) > 0 for o in boxes):
                    continue
                neg_n += 1
                fire["G"] += int(evidence(im, pb, bg) >= K3)
                fire["Gc"] += int(evidence(im, pb, bg, chroma=True) >= K3)

night = {
    "frames": frames_seen, "veh": tot, "neg": neg_n,
    "G": {"recall": round(hit["G"] / max(1, tot), 3), "neg_fire": round(fire["G"] / max(1, neg_n), 4)},
    "G_chroma": {"recall": round(hit["Gc"] / max(1, tot), 3), "neg_fire": round(fire["Gc"] / max(1, neg_n), 4)},
}
print("NIGHT", json.dumps(night, ensure_ascii=False), flush=True)

# ---------------- 2) 합성 짝 60쌍 ----------------
frames = {}
if FRAMES_DIR.exists():
    for cam in sorted(p for p in FRAMES_DIR.iterdir() if p.is_dir()):
        fl = sorted(cam.glob("*.jpg")) + sorted(cam.glob("*.png"))
        if len(fl) >= 6:
            frames[cam.name] = fl
bgsB = {}
for name, fl in frames.items():
    smp = [read(f) for f in fl[:: max(1, len(fl) // 24)]]
    smp = [x for x in smp if x is not None]
    bgsB[name] = np.median(np.stack(smp).astype(np.float32), axis=0) if smp else None


def lamp_mask(c):
    bgr = c.astype(np.int16)
    v = bgr.max(axis=2)
    s = v - bgr.min(axis=2)
    m = (((v >= 165) & (s >= 30)) | (v >= 215)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), 1)


def paste(dst, patch, x, y, feather=2):
    h, w = patch.shape[:2]
    roi = dst[y:y + h, x:x + w].astype(np.float32)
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
ATTEN = 0.55
made = []
tries = 0
while len(made) < 60 and tries < 900:
    tries += 1
    if not frames:
        break
    cam = rng2.choice(list(frames))
    fl = frames[cam]
    if len(fl) < 6:
        continue
    fa = rng2.choice(fl)
    ia = read(fa)
    if ia is None:
        continue
    rr = det.predict(ia, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
    boxes = [[int(v) for v in b] for b in rr.boxes.xyxy]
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

syn = {"n": len(made)}
for tag, chroma in (("G", False), ("G_chroma", True)):
    off_ok = sum(1 for m in made if evidence(m["off"], m["box"], m["bg"], chroma=chroma) < K3)
    on_ok = sum(1 for m in made if evidence(m["on"], m["box"], m["bg"], chroma=chroma) >= K3)
    syn[tag] = {"off_recall": round(off_ok / max(1, len(made)), 3),
                "on_recall": round(on_ok / max(1, len(made)), 3)}

out = {"night": night, "syn": syn}
(RES / "hue_gate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("SYN", json.dumps(syn, ensure_ascii=False))
print("saved", RES / "hue_gate.json")
