"""ITS 고정 CCTV vs 차량 탑재 1080p — 차량 크기·등화 근거 픽셀 규모 비교"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def evidence(c):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    return (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def count(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    c = img[max(0, y1):y2, max(0, x1):x2]
    if c.size == 0:
        return 0, 0
    ev = evidence(c)
    ev[: int(c.shape[0] * 0.45)] = False
    return int(ev.sum()), c.shape[1] * c.shape[0]


from ultralytics import YOLO  # noqa: E402

det = YOLO("yolov8n.pt")


def stat(vals):
    if not vals:
        return {}
    a = np.array(vals, dtype=float)
    return {"n": int(a.size), "median": round(float(np.median(a)), 1),
            "p25": round(float(np.percentile(a, 25)), 1),
            "p75": round(float(np.percentile(a, 75)), 1),
            "max": round(float(a.max()), 1)}


out = {}
# 1) ITS 고정 CCTV (720x480)
its = Path(r"D:\Cache\its_frames_1210")
widths, evs = [], []
if its.exists():
    for cam in sorted(p for p in its.iterdir() if p.is_dir()):
        fl = sorted(cam.glob("f_*.png"))
        for f in fl[:30]:
            im = read(f)
            if im is None:
                continue
            r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
            for b in r.boxes.xyxy:
                bx = [int(v) for v in b]
                w = bx[2] - bx[0]
                if w < 14 or bx[3] - bx[1] < 10:
                    continue
                e, _ = count(im, bx)
                widths.append(w)
                evs.append(e)
out["its"] = {"box_w": stat(widths), "evidence_px": stat(evs),
              "frames_dir": str(its), "note": "720x480 fixed wide-angle CCTV"}

# 2) 차량 탑재 1080p (유튜브 블랙박스 프레임)
yt = Path(r"D:\Cache\yt_stealth")
w2, e2 = [], []
for vid in sorted(p for p in yt.iterdir() if p.is_dir()):
    for f in sorted(vid.glob("f_*.jpg")):
        im = read(f)
        if im is None:
            continue
        r = det.predict(im, imgsz=960, conf=0.3, classes=[2, 5, 7], verbose=False)[0]
        for b in r.boxes.xyxy:
            bx = [int(v) for v in b]
            w = bx[2] - bx[0]
            if w < 40 or bx[3] - bx[1] < 25:
                continue
            e, _ = count(im, bx)
            w2.append(w)
            e2.append(e)
out["dashcam"] = {"box_w": stat(w2), "evidence_px": stat(e2),
                  "note": "1080p dashcam frames (3 clips, 71 frames)"}
out["ratio"] = {
    "box_w_median": round(out["dashcam"]["box_w"]["median"] / max(1e-6, out["its"]["box_w"]["median"]), 1),
    "evidence_median": round(out["dashcam"]["evidence_px"]["median"] / max(1e-6, out["its"]["evidence_px"]["median"]), 1),
}
RES.mkdir(exist_ok=True)
(RES / "scale_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
