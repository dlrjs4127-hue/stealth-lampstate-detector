"""소등 라벨 후보 대량 수집 (E55)

전략: 판정을 잘하는 규칙을 만드는 게 아니라, **사람이 라벨링할 후보를 대량으로 모은다.**
      느슨한 조건(차량 크기 45px+, 크롭 하단 절반에 밝은 픽셀(V≥190)이 거의 없음)으로 후보를 뽑는다.
      이후 사람이 시트를 보고 진짜 소등 차만 라벨 → ITS 도메인 소등 라벨 세트.

사용
  python src/harvest_loose.py --cameras 8 --seconds 20 --out D:\\Cache\\unlit_pool
"""
import argparse
import json
import math
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import lamp_features as L
from stealth_lamp_watch import OnnxDetector

API = "https://openapi.its.go.kr:9443/cctvInfo"
SECRETS = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\config\secrets.local.json")


def api_key():
    return str(json.loads(SECRETS.read_text(encoding="utf-8")).get("its_api_key", "")).strip()


def cameras():
    key = api_key()
    bbox = "minX=126.85&maxX=127.20&minY=37.35&maxY=37.62"
    url = f"{API}?apiKey={urllib.parse.quote(key)}&type=json&cctvType=2&getType=json&{bbox}"
    with urllib.request.urlopen(url, timeout=25) as r:
        return json.loads(r.read().decode("utf-8")).get("response", {}).get("data", [])


def grab(cam, seconds, dst):
    dst.mkdir(parents=True, exist_ok=True)
    mp4 = dst / "clip.mp4"
    req = urllib.request.Request(cam["cctvurl"], headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.time(); chunks = []; total = 0
    with urllib.request.urlopen(req, timeout=15) as r:
        while time.time() - t0 < seconds and total < 12 * 1024 * 1024:
            b = r.read(262144)
            if not b:
                break
            chunks.append(b); total += len(b)
    mp4.write_bytes(b"".join(chunks))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", "fps=2",
                    str(dst / "f_%03d.png")], check=False, capture_output=True, timeout=180)
    return sorted(dst.glob("f_*.png"))


def unlit_score(crop):
    """느슨한 소등 후보 점수: 하단 50%의 밝은 픽셀 비율과 최대 밝기."""
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    low = v[int(h * 0.5):, :]
    bright = float((low >= 190).mean())
    peak = float(np.percentile(low, 99))
    red = crop[:, :, 2].astype(np.int16) - np.maximum(crop[:, :, 1], crop[:, :, 0]).astype(np.int16)
    red_px = float((red[int(h * 0.5):, :] > 40).mean())
    return {"bright_frac_low": round(bright, 4), "peak_low": round(peak, 1),
            "red_frac_low": round(red_px, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", type=int, default=8)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--out", default=r"D:\Cache\unlit_pool")
    ap.add_argument("--min-width", type=int, default=45)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)

    cams = cameras()
    # 경부/수도권 위주로 고르게 분산
    cams = [c for c in cams if "경부" in c["cctvname"] or "수도권" in c["cctvname"]][: a.cameras]
    print("cameras", [c["cctvname"] for c in cams], flush=True)
    rows = []
    for cam in cams:
        safe = "".join(ch if ch.isalnum() else "_" for ch in cam["cctvname"])[:40]
        frames = grab(cam, a.seconds, out / "frames" / safe)
        if not frames:
            continue
        for fi, p in enumerate(frames):
            img = L.read_image(p)
            if img is None:
                continue
            for d in det(img):
                w = d["box"][2] - d["box"][0]
                if w < a.min_width:
                    continue
                crop = L.crop_with_pad(img, d["box"], 0.08)
                s = unlit_score(crop)
                # 느슨한 후보: 하단에 밝은 픽셀이 0.5% 미만이거나 붉은 픽셀이 0.2% 미만
                if s["bright_frac_low"] < 0.005 or s["red_frac_low"] < 0.002:
                    name = f"{safe}_{fi:03d}_{int(d['box'][0])}.jpg"
                    cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
                        str(out / "crops" / name)) if (out / "crops").exists() or (out / "crops").mkdir(parents=True, exist_ok=True) is None else None
                    rows.append({"camera": cam["cctvname"], "frame": fi, "width": w,
                                 "crop": f"crops/{name}", **s, "human_label": ""})
        print(cam["cctvname"], "candidates so far", len(rows), flush=True)

    import csv
    with open(out / "pool.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["camera", "frame", "width", "crop",
                                           "bright_frac_low", "peak_low", "red_frac_low", "human_label"])
        w.writeheader(); w.writerows(rows)

    # 시트
    imgs, labels = [], []
    for r in rows:
        im = L.read_image(out / r["crop"])
        if im is None:
            continue
        imgs.append(im); labels.append(f"#{len(imgs)}")
    per = 24
    for k in range(0, len(imgs), per):
        chunk = imgs[k:k + per]
        canvas = np.full((math.ceil(len(chunk) / 6) * 172, 6 * 158, 3), 255, np.uint8)
        for j, im in enumerate(chunk):
            rr, cc = divmod(j, 6)
            t = cv2.resize(im, (150, 150), interpolation=cv2.INTER_NEAREST)
            y0 = rr * 172 + 20; x0 = cc * 158 + 4
            canvas[y0:y0 + 150, x0:x0 + 150] = t
            cv2.putText(canvas, labels[k + j], (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
            str(out / f"sheet_{k//per+1}.jpg"))
    summary = {"cameras": len(cams), "candidates": len(rows), "sheets": math.ceil(len(imgs) / per) if imgs else 0}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
