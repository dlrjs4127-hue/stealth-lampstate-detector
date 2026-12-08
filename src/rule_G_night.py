"""규칙 G를 이 밤 회차에 적용 + 3프레임 시간 확정

표본: runs_audit/20261206_2221/frames, 20261206_2159/frames (실제 야간 CCTV)
- 단일 프레임 판정: v1 / F / G
- 시간 확정: 같은 카메라 연속 3프레임 중 2프레임 이상 근거(IoU>0.3 매칭) → 점등 확정
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
RUNS = [ROOT / "runs_audit" / "20261206_2221" / "frames",
        ROOT / "runs_audit" / "20261206_2159" / "frames"]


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


from ultralytics import YOLO  # noqa: E402

det = YOLO("yolov8n.pt")
sing = {k: [0, 0] for k in ("v1", "F", "G")}
neg = {"F": [0, 0], "G": [0, 0], "G_conf": [0, 0]}
conf = {"F": [0, 0], "G": [0, 0]}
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
        # 프레임별 검출 + 근거
        # 카메라별 고정 음성 좌표(프레임 간 같은 위치 → 시간 확정 비교 가능)
        fixed = []
        H0, W0 = imgs[0].shape[:2]
        for _ in range(6):
            w = rng.randint(16, 44); h = rng.randint(12, 32)
            fixed.append([rng.randint(0, max(1, W0 - w - 1)),
                          rng.randint(int(H0 * 0.5), max(int(H0 * 0.5) + 1, H0 - h - 1)), w, h])
        per_frame = []
        for fi, im in enumerate(imgs):
            r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
            boxes, sc = [], {"v1": [], "F": [], "G": []}
            for b in r.boxes.xyxy:
                bx = [float(v) for v in b]
                if bx[2] - bx[0] < 14 or bx[3] - bx[1] < 10:
                    continue
                boxes.append(bx)
                sc["v1"].append(count(im, bx, bg, red=False, lc=False))
                sc["F"].append(count(im, bx, bg, red=False))
                sc["G"].append(count(im, bx, bg, red=True))
                for k in ("v1", "F", "G"):
                    sing[k][0] += int(sc[k][-1] >= 3)
                    sing[k][1] += 1
            per_frame.append({"im": im, "boxes": boxes, "sc": sc, "neg": []})
            for (fx, fy, fw, fh) in fixed:
                pb = [fx, fy, fx + fw, fy + fh]
                if any(iou(pb, o) > 0 for o in boxes):
                    continue
                nf = count(im, pb, bg, red=False)
                ng = count(im, pb, bg, red=True)
                neg["F"][0] += int(nf >= 3); neg["F"][1] += 1
                neg["G"][0] += int(ng >= 3); neg["G"][1] += 1
                per_frame[-1]["neg"].append([pb, nf, ng])
        img_n += len(imgs)
        # 시간 확정: 가운데 프레임 검출이 인접 프레임과 IoU>0.3 매칭될 때 다수결
        for k in ("F", "G"):
            for i in range(1, len(per_frame) - 1):
                cur = per_frame[i]
                for bi, b in enumerate(cur["boxes"]):
                    votes = int(cur["sc"][k][bi] >= 3)
                    matched = 0
                    for j in (i - 1, i + 1):
                        for bj, b2 in enumerate(per_frame[j]["boxes"]):
                            if iou(b, b2) > 0.3:
                                matched += 1
                                votes += int(per_frame[j]["sc"][k][bj] >= 3)
                    if matched:
                        conf[k][0] += int(votes >= 2)
                        conf[k][1] += 1
            for i in range(1, len(per_frame) - 1):
                for pb, nf, ng in per_frame[i]["neg"]:
                    v = int((ng if k == "G" else nf) >= 3)
                    m = 0
                    for j in (i - 1, i + 1):
                        for pb2, nf2, ng2 in per_frame[j]["neg"]:
                            if iou(pb, pb2) > 0.3:
                                m += 1
                                v += int((ng2 if k == "G" else nf2) >= 3)
                    if m:
                        neg["G_conf" if k == "G" else "F_conf"] = neg.get("G_conf" if k == "G" else "F_conf", [0, 0])
                        key = "G_conf" if k == "G" else "F_conf"
                        neg[key][0] += int(v >= 2)
                        neg[key][1] += 1
    print("frames", img_n, flush=True)

out = {
    "frames": img_n,
    "single": {k: {"hit": v[0], "n": v[1], "rate": round(v[0] / max(1, v[1]), 3)} for k, v in sing.items()},
    "conf3": {k: {"hit": v[0], "n": v[1], "rate": round(v[0] / max(1, v[1]), 3)} for k, v in conf.items()},
    "neg": {k: {"fire": v[0], "n": v[1], "rate": round(v[0] / max(1, v[1]), 3)} for k, v in neg.items() if v[1]},
}
RES.mkdir(exist_ok=True)
(RES / "rule_G_night.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
