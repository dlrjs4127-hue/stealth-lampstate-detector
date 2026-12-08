"""합성 소등 검증 v2 — 짝 대조군(paired A/B)

같은 차체를 같은 위치에 두 번 붙인다.
  A(점등) : 원본 차체(램프 유지)에 조도 감쇠만
  B(미점등): 램프 영역 인페인팅 + 조도 감쇠
차이는 오직 '램프를 지웠는가' 하나다. 따라서 B에서 근거가 사라지고 A에서 근거가 남으면,
규칙이 램프 픽셀을 보고 판정한다는 직접 증거가 된다.

추가 처리(현실성)
  - 차체 아래 접촉 그림자(반투명 타원) 합성
  - 붙인 영역 경계에 1px 페더링
  - 국소 노이즈 추가

산출물 results/synthetic_off_paired.json, report/figs/fig23_synth_paired.jpg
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
FIG = ROOT / "report" / "figs"


def read(p):
    im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    return im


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
        return 0
    ev = evidence(c)
    ev[: int(c.shape[0] * 0.45)] = False
    return int(ev.sum())


def rule_F(img, box, bg):
    x1, y1, x2, y2 = [int(v) for v in box]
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


def lamp_mask(c):
    bgr = c.astype(np.int16)
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    m = (((v >= 165) & (sat >= 30)) | (v >= 215)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), 1)


def paste(dst, patch, x, y, feather=2):
    h, w = patch.shape[:2]
    roi = dst[y:y + h, x:x + w].astype(np.float32)
    p = patch.astype(np.float32)
    if feather > 0:
        m = np.ones((h, w), np.float32)
        e = np.zeros((h, w), np.float32)
        cv2.ellipse(e, (w // 2, h // 2), (max(1, w // 2 - 1), max(1, h // 2 - 1)), 0, 0, 360, 1.0, -1)
        e = cv2.GaussianBlur(e, (2 * feather + 1, 2 * feather + 1), 0)
        m = np.clip(0.35 + 0.65 * e, 0, 1)
        m = m[:, :, None]
    else:
        m = 1.0
    out = roi * (1 - m) + p * m
    dst[y:y + h, x:x + w] = np.clip(out, 0, 255).astype(np.uint8)
    return dst


def shadow(dst, x, y, w, h):
    layer = dst.copy()
    cv2.ellipse(layer, (x + w // 2, y + h - 1), (max(2, int(w * 0.55)), max(1, int(h * 0.14))), 0, 0, 360, (0, 0, 0), -1)
    return cv2.addWeighted(layer, 0.35, dst, 0.65, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default=r"D:\Cache\its_frames_1210")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--atten", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    from ultralytics import YOLO
    det = YOLO("yolov8n.pt")
    rng = random.Random(a.seed)
    np.random.seed(a.seed)
    fdir = Path(a.frames_dir)
    cams = sorted(p for p in fdir.iterdir() if p.is_dir() and any(p.glob("f_*.png")))
    if not cams:
        raise SystemExit("no frames under " + str(fdir))

    frames, bgs = {}, {}
    for c in cams:
        fl = sorted(c.glob("f_*.png"))
        frames[c.name] = fl
        sample = [read(f) for f in fl[:: max(1, len(fl) // 24)]]
        sample = [x for x in sample if x is not None]
        bgs[c.name] = np.median(np.stack(sample).astype(np.float32), axis=0) if sample else None

    made = []
    tries = 0
    while len(made) < a.n and tries < a.n * 15:
        tries += 1
        cam = rng.choice([c.name for c in cams])
        fl = frames[cam]
        if len(fl) < 6:
            continue
        fa = rng.choice(fl)
        ia = read(fa)
        if ia is None:
            continue
        r = det.predict(ia, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
        boxes = [[int(v) for v in b] for b in r.boxes.xyxy]
        boxes = [b for b in boxes if b[2] - b[0] >= 16 and b[3] - b[1] >= 11]
        if not boxes:
            continue
        x1, y1, x2, y2 = rng.choice(boxes)
        w, h = x2 - x1, y2 - y1
        c = ia[y1:y2, x1:x2].copy()
        lm = lamp_mask(c)
        if lm.sum() < 4:
            continue
        body_off = cv2.inpaint(c, lm, 3, cv2.INPAINT_TELEA)
        body_off = np.clip(body_off.astype(np.float32) * a.atten, 0, 255).astype(np.uint8)
        # 램프는 발광체라 주변 조도 감쇠를 받지 않는다. 차체만 감쇠시켜 A(점등) 대조군을 만든다.
        m3 = (lm > 0)[:, :, None]
        body_on = np.where(m3, c, np.clip(c.astype(np.float32) * a.atten, 0, 255)).astype(np.uint8)

        # 목적지: 같은 카메라의 다른 프레임
        fb = rng.choice([f for f in fl if f != fa])
        ib = read(fb)
        if ib is None:
            continue
        r2 = det.predict(ib, imgsz=640, conf=0.3, classes=[2, 5, 7], verbose=False)[0]
        obs = [[int(v) for v in b] for b in r2.boxes.xyxy]
        y0 = int(ib.shape[0] * 0.52)
        placed = False
        for _ in range(25):
            px = rng.randint(0, max(0, ib.shape[1] - w - 1))
            py = rng.randint(y0, max(y0 + 1, ib.shape[0] - h - 1))
            pb = [px, py, px + w, py + h]
            if any(max(0, min(pb[2], o[2]) - max(pb[0], o[0])) * max(0, min(pb[3], o[3]) - max(pb[1], o[1])) > 20 for o in obs):
                continue
            base = shadow(ib.copy(), px, py, w, h)
            img_off = paste(base.copy(), body_off, px, py)
            img_on = paste(base.copy(), body_on, px, py)
            noise = np.random.normal(0, 2.2, img_off.shape)
            img_off = np.clip(img_off + noise, 0, 255).astype(np.uint8)
            img_on = np.clip(img_on + noise, 0, 255).astype(np.uint8)
            made.append({"cam": cam, "src": fa.name, "dst": fb.name, "box": pb, "w": w, "h": h,
                         "off": img_off, "on": img_on, "bg": bgs.get(cam), "atten": a.atten})
            placed = True
            break
        if not placed:
            continue

    res = {}
    for name, fn in (("v1", lambda im, bx, bg: rule_v1(im, bx)),
                     ("F", lambda im, bx, bg: rule_F(im, bx, bg))):
        off_ev = [fn(m["off"], m["box"], m["bg"]) for m in made]
        on_ev = [fn(m["on"], m["box"], m["bg"]) for m in made]
        off_none = sum(1 for v in off_ev if v < 3)
        on_hit = sum(1 for v in on_ev if v >= 3)
        # 짝별 분리도(A는 점등, B는 미점등)
        both_ok = sum(1 for o, l in zip(off_ev, on_ev) if o < 3 and l >= 3)
        fire = neg = 0
        for m in made[:30]:
            im = m["off"]
            for _ in range(6):
                w = rng.randint(16, 40)
                h = rng.randint(12, 30)
                px = rng.randint(0, max(0, im.shape[1] - w - 1))
                py = rng.randint(y0 if False else int(im.shape[0] * 0.52), max(int(im.shape[0] * 0.52) + 1, im.shape[0] - h - 1))
                pb = [px, py, px + w, py + h]
                ix = max(0, min(pb[2], m["box"][2]) - max(pb[0], m["box"][0]))
                iy = max(0, min(pb[3], m["box"][3]) - max(pb[1], m["box"][1]))
                if ix * iy > 0:
                    continue
                neg += 1
                if fn(im, pb, m["bg"]) >= 3:
                    fire += 1
        res[name] = {
            "n": len(made),
            "off_no_evidence": off_none,
            "off_recall": round(off_none / max(1, len(made)), 3),
            "on_evidence": on_hit,
            "on_recall": round(on_hit / max(1, len(made)), 3),
            "paired_correct": both_ok,
            "paired_accuracy": round(both_ok / max(1, len(made)), 3),
            "paste_neg": neg,
            "paste_false_rate": round(fire / max(1, neg), 3),
            "off_mean_ev": round(float(np.mean(off_ev)), 2),
            "on_mean_ev": round(float(np.mean(on_ev)), 2),
        }
        print(name, res[name], flush=True)

    RES.mkdir(exist_ok=True)
    out = {"atten": a.atten, "n": len(made), "frames_dir": str(fdir), "results": res}
    (RES / f"synthetic_off_paired_a{int(a.atten * 100)}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # 그림: 점등/미점등 짝 6쌍을 3쌍씩 한 줄로 (가로로 길게, 페이지 안에 들어가게)
    pick = rng.sample(made, min(4, len(made)))
    tiles = []
    for m in pick:
        x1, y1, x2, y2 = m["box"]
        pad = 18
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2 = min(m["off"].shape[1], x2 + pad)
        cy2 = min(m["off"].shape[0], y2 + pad)
        for tag, im, col in (("A", m["on"], (0, 255, 0)), ("B", m["off"], (0, 0, 255))):
            t = cv2.resize(im[cy1:cy2, cx1:cx2], (300, 200), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(t, (0, 0), (299, 199), col, 1)
            cv2.putText(t, tag, (6, 194), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            tiles.append(t)
    while len(tiles) % 8:
        tiles.append(np.zeros((200, 300, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    FIG.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 93])[1].tofile(str(FIG / "fig23_synth_paired.jpg"))
    print("saved", FIG / "fig23_synth_paired.jpg", flush=True)


if __name__ == "__main__":
    main()
