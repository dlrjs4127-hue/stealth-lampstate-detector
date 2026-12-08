"""이전 캡처(3주치) 독립 검증 — 튜닝에 쓰지 않은 표본으로 최종 규칙 확인

입력: D:\\Cache\\its_night\\<회차>\\<카메라>\\frame_*.png (2026-11-20 ~ 12-08)
규칙
  v1 : 하단 45% 포화·백색·적색 픽셀 3개 이상
  F  : v1 증거 & 정적 배경(같은 회차 3프레임 중앙값) 150 미만 & 7x7 국소 대비 22 이상
지표
  vehicle_n, evidence_rate(점등 근거율), no_evidence_n
  neg_n, neg_fire(v1/F)
산출물
  results/prev_validate.json
  report/figs/fig22_prev_audit.jpg  (근거 없음 차량 크롭 시트)
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
SRC = Path(r"D:\Cache\its_night")
RES = ROOT / "results"
CROSS_BG = {}


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def evidence(c):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    return (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def score_v1(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    c = img[max(0, y1):y2, max(0, x1):x2]
    if c.size == 0:
        return 0
    ev = evidence(c)
    ev[: int(c.shape[0] * 0.45)] = False
    return int(ev.sum())


def score_F(img, box, bg):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=0)
    ap.add_argument("--per-cam", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    from ultralytics import YOLO
    det = YOLO("yolov8n.pt")
    rng = random.Random(a.seed)
    rounds = sorted([p for p in SRC.iterdir() if p.is_dir()])
    if a.max_rounds:
        rounds = rounds[-a.max_rounds:]

    # 카메라별 정적 배경: 회차를 넘나들며 표본화한 중앙값(지나가는 차에 오염되지 않게)
    per_cam_rounds = defaultdict(list)
    for rd in rounds:
        if not rd.is_dir():
            continue
        for c in rd.iterdir():
            if c.is_dir():
                per_cam_rounds[c.name].append(c)
    global CROSS_BG
    for name, dirs in per_cam_rounds.items():
        pics = []
        for d in dirs[::4]:
            for f in sorted(d.glob("frame_*.png"))[:1]:
                im = read(f)
                if im is not None:
                    pics.append(im)
            if len(pics) >= 40:
                break
        if pics:
            CROSS_BG[name] = np.median(np.stack(pics).astype(np.float32), axis=0)
    print("bg cameras", len(CROSS_BG), flush=True)

    stats = defaultdict(lambda: {"img": 0, "veh": 0, "ev_v1": 0, "ev_F": 0,
                                 "neg": 0, "fire_v1": 0, "fire_F": 0})
    no_ev = []
    total = {"rounds": 0, "img": 0, "veh": 0, "ev_v1": 0, "ev_F": 0,
             "neg": 0, "fire_v1": 0, "fire_F": 0}

    for rd in rounds:
        if not rd.is_dir():
            continue
        total["rounds"] += 1
        cams = [c for c in rd.iterdir() if c.is_dir()]
        for cam in sorted(cams):
            fl = sorted(cam.glob("frame_*.png"))[: a.per_cam]
            imgs = [(f, read(f)) for f in fl]
            imgs = [(f, im) for f, im in imgs if im is not None]
            if not imgs:
                continue
            bg = CROSS_BG.get(cam.name)
            if bg is None:
                bg = np.median(np.stack([im for _, im in imgs]).astype(np.float32), axis=0)
            for f, im in imgs:
                r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
                boxes = [[int(v) for v in b] for b in r.boxes.xyxy]
                s = stats[cam.name]
                s["img"] += 1
                total["img"] += 1
                for bx in boxes:
                    w, h = bx[2] - bx[0], bx[3] - bx[1]
                    if w < 14 or h < 10:
                        continue
                    s["veh"] += 1
                    total["veh"] += 1
                    v1 = score_v1(im, bx) >= 3
                    ff = score_F(im, bx, bg) >= 3
                    s["ev_v1"] += int(v1)
                    s["ev_F"] += int(ff)
                    total["ev_v1"] += int(v1)
                    total["ev_F"] += int(ff)
                    if not ff and len(no_ev) < 400:
                        no_ev.append({"round": rd.name, "cam": cam.name, "file": f.name,
                                      "box": bx, "v1": int(v1), "w": w, "h": h,
                                      "img": im.copy()})
                for _ in range(3):
                    w = rng.randint(16, 44)
                    h = rng.randint(12, 32)
                    x = rng.randint(0, max(0, im.shape[1] - w - 1))
                    y = rng.randint(int(im.shape[0] * 0.5), max(int(im.shape[0] * 0.5) + 1, im.shape[0] - h - 1))
                    pb = [x, y, x + w, y + h]
                    if any(max(0, min(pb[2], b[2]) - max(pb[0], b[0])) * max(0, min(pb[3], b[3]) - max(pb[1], b[1])) > 0 for b in boxes):
                        continue
                    s["neg"] += 1
                    total["neg"] += 1
                    s["fire_v1"] += int(score_v1(im, pb) >= 3)
                    s["fire_F"] += int(score_F(im, pb, bg) >= 3)

    def rate(d, k, n):
        return round(d[k] / max(1, d[n]), 3)

    out = {
        "total": {**total, "evidence_rate_v1": rate(total, "ev_v1", "veh"),
                  "evidence_rate_F": rate(total, "ev_F", "veh"),
                  "neg_fire_v1": rate(total, "fire_v1", "neg"),
                  "neg_fire_F": rate(total, "fire_F", "neg")},
        "per_camera": {k: {**v, "evidence_rate_F": rate(v, "ev_F", "veh"),
                           "neg_fire_F": rate(v, "fire_F", "neg")} for k, v in sorted(stats.items())},
        "no_evidence_n": len(no_ev),
    }
    RES.mkdir(exist_ok=True)
    (RES / "prev_validate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("total", out["total"], flush=True)
    print("no_evidence", len(no_ev), flush=True)

    # 근거 없음 차량 시트(확대 검수용)
    pick = rng.sample(no_ev, min(16, len(no_ev)))
    tiles = []
    for it in pick:
        im = it["img"].copy()
        x1, y1, x2, y2 = it["box"]
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 255), 1)
        pad = 18
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(im.shape[1], x2 + pad), min(im.shape[0], y2 + pad)
        tile = cv2.resize(im[cy1:cy2, cx1:cx2], (170, 120), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"{it['w']}x{it['h']} v1={it['v1']}", (4, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        tiles.append(tile)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros((120, 170, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        sheet = np.vstack(rows)
        outp = ROOT / "report" / "figs" / "fig22_prev_audit.jpg"
        cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(outp))
        print("sheet", outp, flush=True)


if __name__ == "__main__":
    main()
