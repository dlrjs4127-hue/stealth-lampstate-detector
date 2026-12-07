"""야간 영상에서 소등 차량 후보 수확 (E54)

목적: 실제 소등 차량 라벨을 만들기 위한 후보 수확기. 영상에서 차량을 검출하고,
      램프 코어가 없는 크롭을 후보로 뽑아 시트로 만든다(사람이 ON/OFF 확정).
용도: 공개 야간 주행영상(예: VRSD Night)에서 소등 차량 라벨을 확보 → 학습·평가에 사용.

사용
  python src/harvest_unlit.py "D:\\...\\Night_Test_1.mp4" --stride 15 --max 240
출력
  D:\\Cache\\harvest\\<영상명>\\crops\\*.jpg, sheet_*.jpg, harvest.csv, summary.json
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import lamp_features as L
from lamp_core import core_lamp
from stealth_lamp_watch import OnnxDetector

OUT_ROOT = Path(r"D:\Cache\harvest")


def extract(video, fps, dst):
    dst.mkdir(parents=True, exist_ok=True)
    ff = "ffmpeg"
    subprocess.run([ff, "-y", "-v", "error", "-i", str(video), "-vf", f"fps={fps}",
                    str(dst / "f_%04d.jpg")], check=False, capture_output=True, timeout=600)
    return sorted(dst.glob("f_*.jpg"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max", type=int, default=240)
    a = ap.parse_args()
    video = Path(a.video)
    base = OUT_ROOT / video.stem
    frames_dir = base / "frames"
    if not frames_dir.exists() or not any(frames_dir.glob("*.jpg")):
        frames = extract(video, a.fps, frames_dir)[: a.max]
    else:
        frames = sorted(frames_dir.glob("*.jpg"))[: a.max]
    crops_dir = base / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    print("frames", len(frames), flush=True)

    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    rows, imgs, labels = [], [], []
    for fi, p in enumerate(frames):
        img = L.read_image(p)
        if img is None:
            continue
        for d in det(img):
            x1, y1, x2, y2 = d["box"]
            w = x2 - x1
            if w < 60:          # 판정 가능 크기만 수확
                continue
            crop = L.crop_with_pad(img, d["box"], 0.08)
            core = core_lamp(crop)
            if core is not None:
                continue        # 점등 → 소등 후보 아님
            name = f"{fi:04d}_{int(x1)}_{int(y1)}.jpg"
            cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(crops_dir / name))
            rows.append({"frame": fi, "width": w, "box": "|".join(map(str, d["box"])),
                         "crop": f"crops/{name}", "human_label": ""})
            imgs.append(crop)
            labels.append(f"#{len(rows)} w{int(w)}")

    with open(base / "harvest.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "width", "box", "crop", "human_label"])
        w.writeheader()
        w.writerows(rows)

    per = 24
    for k in range(0, len(imgs), per):
        chunk = imgs[k:k + per]
        canvas = np.full((math.ceil(len(chunk) / 6) * 172, 6 * 158, 3), 255, np.uint8)
        for j, im in enumerate(chunk):
            rr, cc = divmod(j, 6)
            t = cv2.resize(im, (150, 150), interpolation=cv2.INTER_NEAREST)
            y0 = rr * 172 + 20
            x0 = cc * 158 + 4
            canvas[y0:y0 + 150, x0:x0 + 150] = t
            cv2.putText(canvas, labels[k + j], (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
            str(base / f"sheet_{k//per+1}.jpg"))

    summary = {"video": str(video), "frames": len(frames), "candidates": len(rows),
               "candidate_rate": round(len(rows) / max(1, len(frames)), 3),
               "sheets": math.ceil(len(imgs) / per) if imgs else 0}
    (base / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
