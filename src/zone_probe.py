"""실제 ITS 야간 차량에 새 증거(포화 광원·국소 대비·위치) 적용 (E81)

합성 대응쌍은 최대 밝기가 205로 클리핑이 없어 검증이 불가능했다.
실제 ITS 야간 프레임에서 차량을 검출하고, 차량별 증거를 계산한 뒤
'램프 증거 있음'과 '전혀 없음' 양 끝단을 6배 확대 시트로 만들어 눈으로 확인한다.

사용
  python src/zone_probe.py --run runs_anomaly/20261208_2110 --stride 12 --top 18
산출물
  results/zone_probe.json
  runs_anomaly/_audit/sheet_zone_lit.jpg, sheet_zone_dark.jpg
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


def features(img, box) -> dict | None:
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 - x1 < 10 or y2 - y1 < 8:
        return None
    crop = img[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    bgr = crop.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    sat = v - mn
    y0 = int(h * 0.5)
    band = slice(y0, h)
    lamp = ((v >= 240) & (sat >= 40)) | ((v >= 250))
    red = (r >= 150) & ((r - np.maximum(g, b)) >= 30)
    body = v[: int(h * 0.45)]
    return {
        "w": w, "h": h,
        "lamp_px": int(lamp.sum()),
        "red_px": int(red[band].sum()),
        "body_mean": round(float(body.mean()), 1) if body.size else 0.0,
        "band_max": int(v[band].max()) if v[band].size else 0,
        "contrast": int(v[band].max() - (body.mean() if body.size else 0)),
        "box": [int(x1), int(y1), int(x2), int(y2)],
    }


def sheet(items, campos, path: Path, cols=6, cell=170):
    rows = (len(items) + cols - 1) // cols
    img = np.full((rows * (cell + 22), cols * cell, 3), 245, np.uint8)
    for i, it in enumerate(items):
        src = read(campos / it["file"])
        if src is None:
            continue
        x1, y1, x2, y2 = it["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = max((x2 - x1) * 3, 48), max((y2 - y1) * 3, 48)
        a, b = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        c, d = int(min(src.shape[1], cx + w / 2)), int(min(src.shape[0], cy + h / 2))
        crop = src[b:d, a:c]
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        rr, cc = divmod(i, cols)
        y0, x0 = rr * (cell + 22), cc * cell
        sc = min(cell / crop.shape[1], cell / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))))
        img[y0 + 20:y0 + 20 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        cv2.putText(img, f"{i} L{it['lamp_px']} R{it['red_px']} C{it['contrast']}",
                    (x0 + 2, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 220), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0 + 20), (x0 + cell - 1, y0 + cell + 19), (200, 200, 200), 1)
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_anomaly/20261208_2110")
    ap.add_argument("--stride", type=int, default=12)
    ap.add_argument("--top", type=int, default=18)
    ap.add_argument("--conf", type=float, default=0.4)
    a = ap.parse_args()

    from ultralytics import YOLO
    y = YOLO("yolov8n.pt")
    run = ROOT / a.run
    feats = []
    for cam_dir in sorted(p for p in (run / "frames").iterdir() if p.is_dir()):
        frames = sorted(cam_dir.glob("f_*.png"))[:: a.stride]
        for f in frames:
            img = read(f)
            if img is None:
                continue
            for res in y.predict(img, imgsz=960, conf=a.conf, classes=[2, 5, 7], verbose=False):
                for bx in res.boxes:
                    box = [int(v) for v in bx.xyxy[0]]
                    ft = features(img, box)
                    if ft:
                        ft.update({"cam": cam_dir.name, "file": f.name, "conf": round(float(bx.conf[0]), 2)})
                        feats.append(ft)

    keys = ["lamp_px", "red_px", "contrast", "body_mean"]
    summary = {k: {"mean": round(float(np.mean([f[k] for f in feats])), 2),
                   "p50": round(float(np.percentile([f[k] for f in feats], 50)), 2),
                   "p95": round(float(np.percentile([f[k] for f in feats], 95)), 2)} for k in keys}
    summary["n"] = len(feats)
    summary["lamp_px_zero"] = sum(1 for f in feats if f["lamp_px"] == 0)
    print(json.dumps(summary, ensure_ascii=False))

    AUD.mkdir(parents=True, exist_ok=True)
    lit = sorted(feats, key=lambda f: -(f["lamp_px"] + f["red_px"]))[: a.top]
    dark = sorted([f for f in feats if f["lamp_px"] == 0], key=lambda f: f["contrast"])[: a.top]
    by_cam = {}
    for it in lit + dark:
        by_cam.setdefault(it["cam"], run / "frames" / it["cam"])
    for name, group in (("lit", lit), ("dark", dark)):
        per = {}
        for it in group:
            per.setdefault(it["cam"], []).append(it)
        for cam, items in per.items():
            sheet(items, run / "frames" / cam, AUD / f"sheet_zone_{name}_{cam.strip('_')[:12]}.jpg")

    RES.mkdir(exist_ok=True)
    (RES / "zone_probe.json").write_text(json.dumps({"summary": summary, "lit": lit, "dark": dark},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print("sheets in", AUD)


if __name__ == "__main__":
    main()
