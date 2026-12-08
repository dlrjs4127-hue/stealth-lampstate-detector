"""추가 방법 6종 동시 검증 (E87)

A) 차량 상자 4배 업스케일 + 램프 전용 검출기(lamp_det.pt)
B) 빛 웅덩이: 정적 배경(프레임 중앙값) 대비 차량 주변 링의 밝기 증가
C) 색온도: 하단 밴드의 난색/한색 우세 픽셀
D) 고정 배경 억제: v1 증거 중 정적 배경에도 밝은 픽셀(가로등·도색·OSD) 제외
E) 국소 대비: v1 증거 중 7x7 주변보다 25 이상 밝은 픽셀만
F) 결합: D + E

지표: 점등 근거율 / 빈 패치 오발률 / 램프제거 철회율
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"


def read(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)


def clamp_box(img, box):
    x1, y1, x2, y2 = box
    return [max(0, int(x1)), max(0, int(y1)), min(img.shape[1], int(x2)), min(img.shape[0], int(y2))]


def crop_of(img, box):
    x1, y1, x2, y2 = clamp_box(img, box)
    if x2 - x1 < 6 or y2 - y1 < 5:
        return None
    return img[y1:y2, x1:x2]


def evidence_mask(c):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    return (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def lamp_mask(c):
    bgr = c.astype(np.int16)
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    m = (((v >= 175) & ((v - mn) >= 35)) | (v >= 225)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)


def m_lamp(img, box, bg, ctx):
    c = crop_of(img, box)
    if c is None:
        return False
    up = cv2.resize(c, None, fx=ctx["up"], fy=ctx["up"], interpolation=cv2.INTER_LANCZOS4)
    r = ctx["lamp"].predict(up, imgsz=320, conf=ctx["conf"], verbose=False)[0]
    return len(r.boxes) >= 1


def m_pool(img, box, bg, ctx):
    if bg is None:
        return False
    x1, y1, x2, y2 = clamp_box(img, box)
    pad = max(6, int((x2 - x1) * 0.6))
    m = np.zeros(img.shape[:2], np.uint8)
    m[max(0, y1 - pad // 2):min(img.shape[0], y2 + pad), max(0, x1 - pad):min(img.shape[1], x2 + pad)] = 1
    m[y1:y2, x1:x2] = 0
    ring = m.astype(bool)
    if ring.sum() < 30:
        return False
    cur = img.max(axis=2).astype(np.float32)
    ref = bg.max(axis=2).astype(np.float32)
    return float(np.median(cur[ring] - ref[ring])) >= 12.0


def m_chroma(img, box, bg, ctx):
    c = crop_of(img, box)
    if c is None:
        return False
    band = c[int(c.shape[0] * 0.45):].astype(np.int16)
    b, g, r = band[:, :, 0], band[:, :, 1], band[:, :, 2]
    v = band.max(axis=2)
    warm = ((r - b) >= 25) & (v >= 120)
    cool = ((b - r) >= 25) & (v >= 120)
    return int(warm.sum()) >= 3 or int(cool.sum()) >= 3


def m_bg(img, box, bg, ctx):
    if bg is None:
        return False
    x1, y1, x2, y2 = clamp_box(img, box)
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return False
    ev = evidence_mask(c)
    ev[:int(c.shape[0] * 0.45)] = False
    bgv = bg[y1:y2, x1:x2].max(axis=2)
    return int((ev & (bgv < 150)).sum()) >= 3


def m_local(img, box, bg, ctx):
    c = crop_of(img, box)
    if c is None:
        return False
    ev = evidence_mask(c)
    ev[:int(c.shape[0] * 0.45)] = False
    g = c.max(axis=2).astype(np.float32)
    base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
    return int((ev & ((g - base) >= 25)).sum()) >= 3


def m_combo(img, box, bg, ctx):
    if bg is None:
        return False
    x1, y1, x2, y2 = clamp_box(img, box)
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return False
    ev = evidence_mask(c)
    ev[:int(c.shape[0] * 0.45)] = False
    g = c.max(axis=2).astype(np.float32)
    base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
    bgv = bg[y1:y2, x1:x2].max(axis=2)
    return int((ev & ((g - base) >= 22) & (bgv < 150)).sum()) >= 3


METHODS = {"A_lamp_up": m_lamp, "B_pool": m_pool, "C_chroma": m_chroma,
           "D_bg_suppress": m_bg, "E_local": m_local, "F_combo": m_combo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_anomaly/20261208_2200")
    ap.add_argument("--neg", type=int, default=240)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--upscale", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    from ultralytics import YOLO
    ctx = {"lamp": YOLO(str(ROOT / "models" / "lamp_det.pt")), "up": a.upscale, "conf": a.conf}
    run = ROOT / a.run
    items = json.loads((ROOT / "runs_anomaly" / "_audit" / "census_items.json").read_text(encoding="utf-8"))
    rng = random.Random(a.seed)
    cam_dirs = [p for p in (run / "frames").iterdir() if p.is_dir()]

    pos, neg = [], []
    for cam_dir in sorted(cam_dirs):
        frames = sorted(cam_dir.glob("f_*.png"))
        if not frames:
            continue
        sample = [read(f) for f in frames[:: max(1, len(frames) // 24)]]
        sample = [s for s in sample if s is not None]
        bg = np.median(np.stack(sample).astype(np.float32), axis=0) if sample else None
        boxes = [i["box"] for i in items if i["cam"] == cam_dir.name]
        names = sorted({i["file"] for i in items if i["cam"] == cam_dir.name})[:8]
        per = max(2, a.neg // max(1, len(cam_dirs) * max(1, len(names))))
        for name in names:
            img = read(cam_dir / name)
            if img is None:
                continue
            for it in [i for i in items if i["cam"] == cam_dir.name and i["file"] == name]:
                pos.append((img, it["box"], bg))
            for _ in range(per):
                if not boxes:
                    break
                ref = rng.choice(boxes)
                w, h = max(8, ref[2] - ref[0]), max(6, ref[3] - ref[1])
                x = rng.randint(0, max(0, img.shape[1] - w - 1))
                y = int(img.shape[0] * 0.55) + rng.randint(0, max(0, int(img.shape[0] * 0.4) - h - 1))
                cand = [x, y, x + w, y + h]
                if any(iou(cand, b) > 0.1 for b in boxes):
                    continue
                neg.append((img, cand, bg))

    out = {}
    for name, fn in METHODS.items():
        on = sum(1 for im, bx, bg in pos if fn(im, bx, bg, ctx))
        fire = sum(1 for im, bx, bg in neg if fn(im, bx, bg, ctx))
        flip_n = flip = 0
        for im, bx, bg in pos[:24]:
            c = crop_of(im, bx)
            if c is None:
                continue
            m = lamp_mask(c)
            if m.sum() == 0:
                continue
            dead = cv2.inpaint(c, m, 4, cv2.INPAINT_TELEA)
            im2 = im.copy()
            x1, y1, x2, y2 = clamp_box(im, bx)
            im2[y1:y2, x1:x2] = dead
            flip_n += 1
            if fn(im, bx, bg, ctx) and not fn(im2, bx, bg, ctx):
                flip += 1
        out[name] = {"pos_n": len(pos), "on_rate": round(on / max(1, len(pos)), 3),
                     "neg_n": len(neg), "neg_fire_rate": round(fire / max(1, len(neg)), 3),
                     "removal_n": flip_n, "flip_rate": round(flip / max(1, flip_n), 3)}
        print(name, out[name], flush=True)

    RES.mkdir(exist_ok=True)
    (RES / "extra_methods.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
