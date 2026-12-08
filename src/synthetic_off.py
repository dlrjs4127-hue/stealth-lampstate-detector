"""합성 소등 차량 검증 (스텔스 한정 마무리)

실제 ITS 야간 배경 + 실제 차량 차체(램프만 제거·조도 감쇠)를 다른 프레임의 빈 도로에 붙여
'소등 차량' 검증 음성 집합을 만든다. 목적: 미점등 재현율을 처음으로 수치화.

비교 규칙
  v1  : 하단 45% 포화/적색 픽셀 3개 이상
  F   : v1 증거 & 정적 배경(<150) & 7x7 국소 대비(>=22)
지표
  off_recall     합성 소등에서 '근거 없음'으로 판정한 비율(높을수록 좋음)
  lit_recall     원본 점등 차량에서 '근거 있음'으로 판정한 비율
  paste_false    합성 프레임의 차량 밖 빈 영역을 잘못 점등으로 본 비율(낮을수록 좋음)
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


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def save(p, im):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(str(p))


def evidence(c):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    return (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def rule_v1(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    c = img[max(0, y1):y2, max(0, x1):x2]
    if c.size == 0:
        return False
    ev = evidence(c)
    ev[: int(c.shape[0] * 0.45)] = False
    return int(ev.sum()) >= 3


def rule_F(img, box, bg):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    c = img[y1:y2, x1:x2]
    if c.size == 0 or bg is None:
        return False
    ev = evidence(c)
    ev[: int(c.shape[0] * 0.45)] = False
    g = c.max(axis=2).astype(np.float32)
    base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
    bgv = bg[y1:y2, x1:x2].max(axis=2)
    return int((ev & ((g - base) >= 22) & (bgv < 150)).sum()) >= 3


def lamp_region(c):
    bgr = c.astype(np.int16)
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    m = (((v >= 165) & (sat >= 30)) | (v >= 215)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), 1)


def head_of_line(img):
    """도로 영역이 시작하는 대략적 y (하단 절반)."""
    return int(img.shape[0] * 0.52)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_anomaly/20261208_2200")
    ap.add_argument("--frames-dir", default="")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--atten", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    from ultralytics import YOLO
    det = YOLO("yolov8n.pt")
    run = ROOT / a.run
    rng = random.Random(a.seed)
    fdir = Path(a.frames_dir) if a.frames_dir else (run / "frames")
    cams = sorted(p for p in fdir.iterdir() if p.is_dir() and any(p.glob("f_*.png")))
    if not cams:
        raise SystemExit("no frames")

    # 카메라별 배경
    bgs, frames = {}, {}
    for c in cams:
        fl = sorted(c.glob("f_*.png"))
        frames[c.name] = fl
        s = [read(f) for f in fl[:: max(1, len(fl) // 24)]]
        s = [x for x in s if x is not None]
        bgs[c.name] = np.median(np.stack(s).astype(np.float32), axis=0) if s else None

    made = []
    tried = 0
    while len(made) < a.n and tried < a.n * 12:
        tried += 1
        cam = rng.choice(cams).name
        fl = frames[cam]
        if len(fl) < 6:
            continue
        fa, fb = rng.sample(fl, 2)
        ia, ib = read(fa), read(fb)
        if ia is None or ib is None:
            continue
        r = det.predict(ia, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
        boxes = [[float(v) for v in b] for b in r.boxes.xyxy]
        if not boxes:
            continue
        box = rng.choice(boxes)
        x1, y1, x2, y2 = [int(v) for v in box]
        w, h = x2 - x1, y2 - y1
        if w < 14 or h < 10:
            continue
        c = ia[y1:y2, x1:x2].copy()
        if c.size == 0:
            continue
        lr = lamp_region(c)
        if lr.sum() < 4:
            continue
        body = cv2.inpaint(c, lr, 3, cv2.INPAINT_TELEA)
        body = np.clip(body.astype(np.float32) * a.atten, 0, 255).astype(np.uint8)
        # 목적지: 같은 카메라의 다른 프레임, 빈 도로 위치
        r2 = det.predict(ib, imgsz=640, conf=0.3, classes=[2, 5, 7], verbose=False)[0]
        obs = [[int(v) for v in b] for b in r2.boxes.xyxy]
        placed = False
        for _ in range(20):
            px = rng.randint(0, max(0, ib.shape[1] - w - 1))
            py = rng.randint(head_of_line(ib), max(head_of_line(ib) + 1, ib.shape[0] - h - 1))
            pb = [px, py, px + w, py + h]
            if any(max(0, min(pb[2], o[2]) - max(pb[0], o[0])) * max(0, min(pb[3], o[3]) - max(pb[1], o[1])) > 20 for o in obs):
                continue
            ib[py:py + h, px:px + w] = body
            placed = True
            made.append({"cam": cam, "src": fa.name, "dst": fb.name, "box": pb,
                         "w": w, "h": h, "img": ib.copy(), "bg": bgs[cam]})
            break
        if not placed:
            continue

    # 점등 대조군: 같은 카메라 원본 점등 차량
    lit = []
    for m in made[:24]:
        fl = frames[m["cam"]]
        im = read(fl[0])
        if im is None:
            continue
        r = det.predict(im, imgsz=640, conf=0.4, classes=[2, 5, 7], verbose=False)[0]
        for b in r.boxes.xyxy:
            bx = [int(v) for v in b]
            if bx[2] - bx[0] >= 14 and bx[3] - bx[1] >= 10:
                lit.append({"img": im, "box": bx, "bg": bgs[m["cam"]]})
                break

    res = {}
    for name, fn in (("v1", lambda im, bx, bg: rule_v1(im, bx)), ("F", rule_F)):
        off_ok = sum(1 for m in made if not fn(m["img"], m["box"], m["bg"]))
        lit_ok = sum(1 for m in lit if fn(m["img"], m["box"], m["bg"]))
        # 차량 밖 빈 영역 오발
        fire = fn_n = 0
        for m in made[:20]:
            im, bg = m["img"], m["bg"]
            for _ in range(6):
                w = rng.randint(16, 40)
                h = rng.randint(12, 30)
                px = rng.randint(0, max(0, im.shape[1] - w - 1))
                py = rng.randint(head_of_line(im), max(head_of_line(im) + 1, im.shape[0] - h - 1))
                pb = [px, py, px + w, py + h]
                ix = max(0, min(pb[2], m["box"][2]) - max(pb[0], m["box"][0]))
                iy = max(0, min(pb[3], m["box"][3]) - max(pb[1], m["box"][1]))
                if ix * iy > 0:
                    continue
                fn_n += 1
                if fn(im, pb, bg):
                    fire += 1
        res[name] = {"synthetic_off_n": len(made),
                     "off_recall": round(off_ok / max(1, len(made)), 3),
                     "lit_n": len(lit), "lit_recall": round(lit_ok / max(1, len(lit)), 3),
                     "paste_neg_n": fn_n, "paste_false_rate": round(fire / max(1, fn_n), 3)}
        print(name, res[name], flush=True)

    RES.mkdir(exist_ok=True)
    (RES / "synthetic_off.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # 시각 검수용 시트
    sheet_paths = []
    tiles = []
    for i, m in enumerate(made[:12]):
        im = m["img"].copy()
        x1, y1, x2, y2 = m["box"]
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 1)
        pad = 26
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(im.shape[1], x2 + pad), min(im.shape[0], y2 + pad)
        tile = cv2.resize(im[cy1:cy2, cx1:cx2], (160, 120), interpolation=cv2.INTER_NEAREST)
        tiles.append(tile)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros((120, 160, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        sheet = np.vstack(rows)
        out = ROOT / "report" / "figs" / "fig21_synthetic_off.jpg"
        save(out, sheet)
        print("sheet", out, flush=True)


if __name__ == "__main__":
    main()
