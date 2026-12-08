"""실제 소등 표본 찾기: 휴게소·영업소의 주차 차량 (E86)

지금까지 소등 확정이 0건이었던 이유는 표본에 없어서였다.
야간 휴게소·요금소 카메라에는 시동을 끄고 주차된 차가 있고, 그 차는 등화가 꺼져 있다.
그 차량들을 후보가 아니라 '실제 소등' 음성 표본으로 쓰기 위해
카메라별로 검출 차량의 증거량을 계산하고, 증거가 낮은 것부터 6배 확대로 뽑는다.

사용
  python src/off_examples.py --run runs_anomaly/20261208_2200 --cams 죽전,서서울,성남
산출물
  results/off_examples.json
  runs_anomaly/_audit/sheet_off_<cam>.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
AUD = ROOT / "runs_anomaly" / "_audit"


def read(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def evidence(img, box):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    c = img[y1:y2, x1:x2]
    h = c.shape[0]
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    band = slice(int(h * 0.45), h)
    ev = (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))
    return {"lamp_px": int(ev[band].sum()),
            "contrast": round(float(v[band].max()) - float(v[: max(1, int(h * 0.4))].mean()), 1),
            "box": [int(x1), int(y1), int(x2), int(y2)]}


def sheet(items, frames_dir, path, cols=5, cell=210):
    rows = (len(items) + cols - 1) // cols
    img = np.full((max(1, rows) * (cell + 24), cols * cell, 3), 245, np.uint8)
    for i, it in enumerate(items):
        src = read(frames_dir / it["file"])
        if src is None:
            continue
        x1, y1, x2, y2 = it["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = max((x2 - x1) * 4, 48), max((y2 - y1) * 4, 48)
        a, b = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        c, d = int(min(src.shape[1], cx + w / 2)), int(min(src.shape[0], cy + h / 2))
        crop = src[b:d, a:c]
        crop = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_LANCZOS4)
        rr, cc = divmod(i, cols)
        y0, x0 = rr * (cell + 24), cc * cell
        sc = min(cell / crop.shape[1], cell / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))))
        img[y0 + 22:y0 + 22 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        cv2.putText(img, f"{i} E{it['lamp_px']} C{int(it['contrast'])}", (x0 + 2, y0 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 220), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0 + 22), (x0 + cell - 1, y0 + cell + 21), (200, 200, 200), 1)
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_anomaly/20261208_2200")
    ap.add_argument("--cams", default="")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()

    from ultralytics import YOLO
    y = YOLO("yolov8n.pt")
    run = ROOT / a.run
    pats = [p.strip() for p in a.cams.split(",") if p.strip()]
    out = {}
    for cam_dir in sorted(p for p in (run / "frames").iterdir() if p.is_dir()):
        if pats and not any(pt in cam_dir.name for pt in pats):
            continue
        items = []
        for f in sorted(cam_dir.glob("f_*.png"))[:: a.stride]:
            img = read(f)
            if img is None:
                continue
            for res in y.predict(img, imgsz=960, conf=a.conf, classes=[2, 5, 7], verbose=False):
                for bx in res.boxes:
                    e = evidence(img, [int(v) for v in bx.xyxy[0]])
                    if e:
                        e.update({"cam": cam_dir.name, "file": f.name})
                        items.append(e)
        if not items:
            continue
        items.sort(key=lambda i: (i["lamp_px"], i["contrast"]))
        out[cam_dir.name] = {"n": len(items),
                             "zero_evidence": sum(1 for i in items if i["lamp_px"] == 0)}
        AUD.mkdir(parents=True, exist_ok=True)
        sheet(items[:20], cam_dir, AUD / f"sheet_off_{cam_dir.name.strip('_')[:14]}.jpg")
        print(cam_dir.name, out[cam_dir.name])

    RES.mkdir(exist_ok=True)
    (RES / "off_examples.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
