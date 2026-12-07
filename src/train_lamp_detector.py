"""전용 램프 검출기 학습 (E58)

문제: 지금까지는 '차량 크롭 전체'를 분류했다. 그래서 차체 하이라이트를 램프로 착각했다.
해결: **램프를 물체로 직접 검출**한다. ON 크롭의 밝은 덩어리를 자동 라벨로 만들어
      YOLOv8n을 학습시키고, OFF 크롭에서는 램프가 검출되지 않아야 한다.

파이프라인
  1) 대응쌍 ON 크롭 → 점광 자동 라벨(lamp bbox) 생성
  2) YOLOv8n 학습(imgsz 128, CPU)
  3) test: ON 검출률 / OFF 오검출률 / balanced accuracy

출력
  D:\\Cache\\lamp_det_dataset\\  (images, labels, data.yaml)
  models/lamp_det.onnx
  results/lamp_detector.json
"""
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
import lamp_features as L
from final_pair_eval_io import load_pairs

DATA = Path(r"D:\Cache\lamp_det_dataset")
SIZE = 128
random.seed(0)


def auto_lamp_boxes(bgr):
    """밝은 점광 후보를 램프 bbox로 변환(자동 라벨)."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.int16)
    bg = cv2.medianBlur(bgr, 9)
    bgv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.int16)
    body = float(np.percentile(v, 60))
    ref = max(float(np.median(bgv)), body)
    excess = v - ref
    mask = ((v >= 165) & (excess >= 30)).astype(np.uint8)
    mask[int(h * 0.85):, :] = 0            # 도로 반사 제거
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < 4 or area > w * h * 0.15:
            continue
        if ww < 2 or hh < 2:
            continue
        pad = 2
        boxes.append((max(0, x - pad), max(0, y - pad),
                      min(w, x + ww + pad), min(h, y + hh + pad)))
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return boxes[:2]


def build_dataset():
    if DATA.exists():
        shutil.rmtree(DATA, ignore_errors=True)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (DATA / sub).mkdir(parents=True, exist_ok=True)
    rows = load_pairs()
    n_on = n_off = 0
    for it in rows:
        if it["split"] == "test":
            continue
        for path, is_on in ((it["on"], True), (it["off"], False)):
            img = L.read_image(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = SIZE / max(h, w)
            rs = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA)
            rh, rw = rs.shape[:2]
            name = f"{Path(path).stem}_{'on' if is_on else 'off'}.jpg"
            split = "train" if random.random() < 0.85 else "val"
            cv2.imencode(".jpg", rs, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
                str(DATA / "images" / split / name))
            lines = []
            if is_on:
                for (x1, y1, x2, y2) in auto_lamp_boxes(rs):
                    cx = (x1 + x2) / 2 / rw
                    cy = (y1 + y2) / 2 / rh
                    bw = (x2 - x1) / rw
                    bh = (y2 - y1) / rh
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                if lines:
                    n_on += 1
                else:
                    (DATA / "images" / split / name).unlink(missing_ok=True)
                    continue
            else:
                n_off += 1
            (DATA / "labels" / split / name.replace(".jpg", ".txt")).write_text("\n".join(lines),
                                                                               encoding="utf-8")
    (DATA / "data.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: lamp\n", encoding="utf-8")
    return n_on, n_off


def train():
    from ultralytics import YOLO
    m = YOLO("yolov8n.pt")
    m.train(data=str(DATA / "data.yaml"), epochs=40, imgsz=SIZE, batch=32, device="cpu",
            workers=0, project=str(Path(r"D:\Cache\lamp_det_runs")), name="v1", exist_ok=True,
            verbose=False, plots=False, seed=0)
    best = Path(r"D:\Cache\lamp_det_runs\v1\weights\best.pt")
    m2 = YOLO(str(best))
    try:
        m2.export(format="onnx", imgsz=SIZE, opset=12)
    except Exception as e:
        print("onnx export skip", e)
    return best


def evaluate(model_path):
    from ultralytics import YOLO
    m = YOLO(str(model_path))
    rows = [i for i in load_pairs() if i["split"] == "test"]
    on_hit = off_hit = n = 0
    detail = []
    for it in rows:
        for path, is_on in ((it["on"], True), (it["off"], False)):
            img = L.read_image(path)
            if img is None:
                continue
            r = m.predict(img, imgsz=SIZE, conf=0.25, verbose=False)[0]
            found = len(r.boxes) > 0 if r.boxes is not None else False
            if is_on and found:
                on_hit += 1
            if (not is_on) and (not found):
                off_hit += 1
            n += 1
            detail.append({"pair": it.get("pair_id", ""), "on_image": is_on, "lamp_found": bool(found)})
    on_rate = on_hit / max(1, n / 2)
    off_rate = off_hit / max(1, n / 2)
    out = {"pairs": n // 2, "on_lamp_recall": round(on_rate, 3),
           "off_no_lamp_rate": round(off_rate, 3),
           "balanced": round((on_rate + off_rate) / 2, 3)}
    (ROOT / "results" / "lamp_detector.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    return out


if __name__ == "__main__":
    if "--train" in sys.argv:
        on_c, off_c = build_dataset()
        print("dataset", on_c, off_c, flush=True)
        best = train()
        print("weights", best, flush=True)
        shutil.copy2(best, ROOT / "models" / "lamp_det.pt")
        onnx = best.with_suffix(".onnx")
        if onnx.exists():
            shutil.copy2(onnx, ROOT / "models" / "lamp_det.onnx")
        print(json.dumps(evaluate(ROOT / "models" / "lamp_det.pt"), ensure_ascii=False))
    else:
        print(json.dumps(evaluate(ROOT / "models" / "lamp_det.pt"), ensure_ascii=False))
