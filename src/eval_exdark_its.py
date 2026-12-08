"""ExDark 파인튜닝 모델을 야간 ITS 프레임에 적용해 보행자 후보를 뽑는다 (E79)

비교: 기존 COCO yolov8n (사람 클래스) vs ExDark 파인튜닝 모델.
측정: 카메라 14대 야간 프레임에서 사람 후보 수, 신뢰도 분포, 크기 분포.
이후 검수 시트로 실제 사람 여부를 확인한다(정밀도).

사용
  python src/eval_exdark_its.py --frames-dir runs_anomaly/20261208_2110/frames
산출물
  results/exdark_its.json
  runs_anomaly/_audit/sheet_exdark_person_*.jpg  (검수용)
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


def load(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default="runs_anomaly/20261208_2110/frames")
    ap.add_argument("--weights", default="models/exdark_person_yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--stride", type=int, default=10)
    a = ap.parse_args()

    from ultralytics import YOLO
    ft = YOLO(str(ROOT / a.weights))
    base = YOLO("yolov8n.pt")

    fdir = ROOT / a.frames_dir
    rows, boxes_all = [], []
    for cam_dir in sorted(p for p in fdir.iterdir() if p.is_dir()):
        frames = sorted(cam_dir.glob("f_*.png"))[:: a.stride]
        n_ft = n_base = 0
        for f in frames:
            img = load(f)
            if img is None:
                continue
            r1 = ft.predict(img, imgsz=640, conf=a.conf, verbose=False, classes=[0])[0]
            r2 = base.predict(img, imgsz=640, conf=a.conf, verbose=False, classes=[0])[0]
            n_ft += len(r1.boxes)
            n_base += len(r2.boxes)
            for b in r1.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                boxes_all.append({"cam": cam_dir.name, "frame": f.name,
                                  "conf": round(float(b.conf[0]), 3),
                                  "w": int(x2 - x1), "h": int(y2 - y1),
                                  "box": [int(x1), int(y1), int(x2), int(y2)]})
        rows.append({"cam": cam_dir.name, "frames": len(frames), "finetuned": n_ft, "coco": n_base})

    RES.mkdir(exist_ok=True)
    out = {"weights": a.weights, "conf": a.conf, "stride": a.stride, "per_cam": rows,
           "totals": {"finetuned": sum(r["finetuned"] for r in rows),
                      "coco": sum(r["coco"] for r in rows)}}
    (RES / "exdark_its.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["totals"], ensure_ascii=False))
    for r in rows:
        print(f"{r['cam'][:28]:30s} frames {r['frames']:3d} ft {r['finetuned']:3d} coco {r['coco']:3d}")

    # 검수 시트: 신뢰도 상위 후보 24개를 문맥 크롭으로
    boxes_all.sort(key=lambda d: -d["conf"])
    AUD.mkdir(parents=True, exist_ok=True)
    top = boxes_all[:24]
    cell, cols = 180, 6
    img = np.full(((len(top) + cols - 1) // cols * (cell + 20), cols * cell, 3), 245, np.uint8)
    index = []
    for i, b in enumerate(top):
        cam_dir = fdir / b["cam"]
        src = load(cam_dir / b["frame"])
        x1, y1, x2, y2 = b["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = max((x2 - x1) * 3, 60), max((y2 - y1) * 3, 60)
        sx, sy = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        ex, ey = int(min(src.shape[1], cx + w / 2)), int(min(src.shape[0], cy + h / 2))
        crop = src[sy:ey, sx:ex]
        rr, cc = divmod(i, cols)
        y0, x0 = rr * (cell + 20), cc * cell
        if crop.size:
            sc = min(cell / crop.shape[1], cell / crop.shape[0])
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))))
            img[y0 + 18:y0 + 18 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        cv2.putText(img, f"{i} {b['conf']}", (x0 + 3, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 220), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0 + 18), (x0 + cell - 1, y0 + cell + 17), (200, 200, 200), 1)
        index.append({"idx": i, **b})
    f = AUD / "sheet_exdark_person_0.jpg"
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(f))
    (AUD / "index_exdark_person.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print("sheet", f)


if __name__ == "__main__":
    main()
