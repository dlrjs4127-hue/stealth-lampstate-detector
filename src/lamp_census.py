"""야간 차량 전수 판정 + 미점등 후보 추출 (E82)

E81에서 확인한 사실: 실제 ITS 야간 프레임에는 램프가 (a) 강한 적색·백색 포화로
나타나고 (b) 차체 하단과 큰 대비를 만든다. 즉 '증거'는 존재한다.
여기서는 한 회차의 모든 검출 차량에 규칙을 적용해 점등/미점등 후보를 나누고,
후보를 6배 확대 시트로 뽑아 눈으로 확인한다.

사용
  python src/lamp_census.py --run runs_anomaly/20261208_2110 --stride 8
산출물
  results/lamp_census.json
  runs_anomaly/_audit/sheet_census_<cam>.jpg
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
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
    crop = img[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    bgr = crop.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    sat = v - mn
    band = slice(int(h * 0.45), h)
    lamp = ((v >= 190) & (sat >= 40)) | (v >= 235)
    red = (r >= 175) & ((r - np.maximum(g, b)) >= 40)
    white = (v >= 200) & (sat < 55)
    body = v[: max(1, int(h * 0.40))]
    bmean = float(body.mean())
    return {
        "w": w, "h": h,
        "lamp_px": int(lamp[band].sum()), "red_px": int(red[band].sum()),
        "white_px": int(white[band].sum()),
        "body_mean": round(bmean, 1),
        "band_max": int(v[band].max()),
        "contrast": round(float(v[band].max()) - bmean, 1),
        "box": [int(x1), int(y1), int(x2), int(y2)],
    }


def classify(f):
    if f["red_px"] >= 3 or f["lamp_px"] >= 3:
        return "on_strong"
    if f["contrast"] >= 40:
        return "on_weak"
    if f["contrast"] >= 20:
        return "ambiguous"
    return "off_candidate"


def sheet(items, frames_dir, path, cols=6, cell=200):
    rows = (len(items) + cols - 1) // cols
    img = np.full((max(1, rows) * (cell + 24), cols * cell, 3), 245, np.uint8)
    for i, it in enumerate(items):
        src = read(frames_dir / it["file"])
        if src is None:
            continue
        x1, y1, x2, y2 = it["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = max((x2 - x1) * 4, 56), max((y2 - y1) * 4, 56)
        a, b = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        c, d = int(min(src.shape[1], cx + w / 2)), int(min(src.shape[0], cy + h / 2))
        crop = src[b:d, a:c]
        crop = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_LANCZOS4)
        rr, cc = divmod(i, cols)
        y0, x0 = rr * (cell + 24), cc * cell
        sc = min(cell / crop.shape[1], cell / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))))
        img[y0 + 22:y0 + 22 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        cv2.putText(img, f"{i} C{int(it['contrast'])} L{it['lamp_px']} R{it['red_px']}",
                    (x0 + 2, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 220), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0 + 22), (x0 + cell - 1, y0 + cell + 21), (200, 200, 200), 1)
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_anomaly/20261208_2110")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.35)
    a = ap.parse_args()

    from ultralytics import YOLO
    y = YOLO("yolov8n.pt")
    run = ROOT / a.run
    items = []
    for cam_dir in sorted(p for p in (run / "frames").iterdir() if p.is_dir()):
        for f in sorted(cam_dir.glob("f_*.png"))[:: a.stride]:
            img = read(f)
            if img is None:
                continue
            for res in y.predict(img, imgsz=960, conf=a.conf, classes=[2, 5, 7], verbose=False):
                for bx in res.boxes:
                    e = evidence(img, [int(v) for v in bx.xyxy[0]])
                    if not e:
                        continue
                    e.update({"cam": cam_dir.name, "file": f.name, "state": classify(e)})
                    items.append(e)

    cnt = Counter(i["state"] for i in items)
    by_cam = defaultdict(Counter)
    for i in items:
        by_cam[i["cam"]][i["state"]] += 1
    print("n", len(items), dict(cnt))
    for cam, c in by_cam.items():
        print(f"{cam[:26]:28s} {dict(c)}")

    out = {"run": a.run, "stride": a.stride, "n": len(items), "counts": dict(cnt),
           "by_cam": {k: dict(v) for k, v in by_cam.items()}}
    RES.mkdir(exist_ok=True)
    (RES / "lamp_census.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "runs_anomaly" / "_audit").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs_anomaly" / "_audit" / "census_items.json").write_text(
        json.dumps(items, ensure_ascii=False), encoding="utf-8")

    AUD.mkdir(parents=True, exist_ok=True)
    offs = [i for i in items if i["state"] == "off_candidate"]
    offs.sort(key=lambda i: i["contrast"])
    if offs:
        per_cam = defaultdict(list)
        for i in offs:
            per_cam[i["cam"]].append(i)
        for cam, group in per_cam.items():
            sheet(group[:24], run / "frames" / cam, AUD / f"sheet_census_off_{cam.strip('_')[:14]}.jpg")
        print("off candidates", len(offs), "sheet dir", AUD)
    else:
        print("미점등 후보 0건")


if __name__ == "__main__":
    main()
