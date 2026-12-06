"""실제 ITS 라이브 실행 + 감사팩 생성 (E41)

목적: 22:30 실제 ITS 스트림에 적용하고, 검출된 모든 사례를 사람/ChatGPT가 검토할 수 있는 형태로 묶는다.

산출물(runs_audit/<stamp>/):
  frames/<camera>/f_*.png        원본 프레임(3fps)
  crops/<camera>/...             검출 크롭(번호판 마스킹)
  crops_sheet_XX.jpg             크롭 콘택트시트(24개씩, 번호·판정 표기)
  fullframes_sheet.jpg           원본 프레임 6장(놓친 차량 점검용)
  detections.csv                 전체 검출 목록(상태·행동·확률·사유)
  README_AUDIT.md                검토 지시문
  summary.json

사용
  python src/live_its_audit.py --cameras 4 --seconds 25
"""
import argparse
import csv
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
import privacy as PV
from plate_masking import PlateDetector, protect as plate_protect
from stealth_lamp_watch import OnnxDetector, IoUTracker, run as pipeline_run

API = "https://openapi.its.go.kr:9443/cctvInfo"
SECRETS = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\config\secrets.local.json")
OUT = ROOT / "runs_audit"
PREFERRED = ("서초", "판교분기점", "달래내1", "상적교", "성남", "양재")


def api_key():
    return str(json.loads(SECRETS.read_text(encoding="utf-8")).get("its_api_key", "")).strip()


def cameras():
    key = api_key()
    bbox = "minX=126.85&maxX=127.20&minY=37.35&maxY=37.62"
    url = f"{API}?apiKey={urllib.parse.quote(key)}&type=json&cctvType=2&getType=json&{bbox}"
    with urllib.request.urlopen(url, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data.get("response", {}).get("data", [])


def pick(cams, n):
    chosen = []
    for pat in PREFERRED:
        for c in cams:
            if pat in c["cctvname"] and c not in chosen:
                chosen.append(c); break
        if len(chosen) >= n:
            break
    return chosen[:n]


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
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", "fps=3",
                    str(dst / "f_%03d.png")], check=False, capture_output=True, timeout=120)
    return sorted(dst.glob("f_*.png"))


def sheet(images, cols=6, cell=150, labels=None, out=None):
    if not images:
        return
    rows = math.ceil(len(images) / cols)
    W = cols * (cell + 8)
    H = rows * (cell + 22)
    canvas = np.full((H, W, 3), 255, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        t = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_NEAREST)
        y0 = r * (cell + 22) + 20; x0 = c * (cell + 8) + 4
        canvas[y0:y0 + cell, x0:x0 + cell] = t
        txt = f"#{i+1}" + (f" {labels[i]}" if labels and i < len(labels) else "")
        cv2.putText(canvas, txt, (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", type=int, default=4)
    ap.add_argument("--seconds", type=int, default=25)
    ap.add_argument("--gate", type=int, default=60)
    a = ap.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M")
    base = OUT / stamp
    base.mkdir(parents=True, exist_ok=True)
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    plate = PlateDetector()

    cams = pick(cameras(), a.cameras)
    print("cameras", [c["cctvname"] for c in cams], flush=True)
    all_rows = []
    sheets = []
    labels = []
    all_crops = []
    full_imgs = []

    for cam in cams:
        name = cam["cctvname"]
        safe = "".join(ch if ch.isalnum() else "_" for ch in name)[:40]
        print("fetch", name, flush=True)
        frames = grab(cam, a.seconds, base / "frames" / safe)
        if not frames:
            print("  no frames", flush=True); continue
        args = type("A", (), {})()
        args.input = str(base / "frames" / safe); args.out = str(base / "run" / safe)
        args.detector = str(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx")
        args.lamp_cnn = str(ROOT / "models" / "lamp_cnn_96.onnx")
        args.no_cnn = False; args.combine = "rescue"; args.view = "auto"
        args.state_model = "stack"; args.min_judge_width = a.gate
        args.conf = 0.30; args.imgsz = 960; args.fps = 3; args.stride = 1
        args.camera = name; args.save_annotated = True; args.privacy = True
        args.profile = str(ROOT / "configs" / "camera_profiles.json")
        s = pipeline_run(args)
        print("  ", {k: s[k] for k in ("vehicles", "on", "off", "unknown", "events")}, flush=True)

        pol = Path(args.out) / "policy_log.jsonl"
        pol_rows = [json.loads(l) for l in pol.read_text(encoding="utf-8").splitlines() if l.strip()] if pol.exists() else []
        # 크롭 저장 + 시트용 수집
        crops_dir = base / "crops" / safe
        crops_dir.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(pol_rows):
            fi = int(r["frame_index"])
            if fi >= len(frames):
                continue
            img = L.read_image(frames[fi])
            if img is None:
                continue
            x1, y1, x2, y2 = r["box"]
            pad = int(0.25 * max(x2 - x1, y2 - y1))
            H, W = img.shape[:2]
            crop = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
            if crop.size == 0:
                continue
            masked, st = plate_protect(crop, plate, conservative=True)
            fp = crops_dir / f"{i:04d}.jpg"
            PV.write_jpeg(fp, masked, 90)
            all_rows.append({"idx": i + 1, "camera": name, "frame": fi, "box": r["box"],
                             "state": r["state"], "action": r["action"], "reasons": ",".join(r["reasons"]),
                             "p_stack": r.get("p_stack"), "p_contrast": r.get("p_contrast"),
                             "plate_masked": st["plates"], "band_masked": st["band"],
                             "crop": str(fp.relative_to(base))})
            all_crops.append(masked)
            labels.append(f"{r['action'][:4]}/{r['state']}")
        # 원본 프레임 몇 장(놓친 차량 점검)
        for p in frames[:: max(1, len(frames) // 3)][:3]:
            im = L.read_image(p)
            if im is not None:
                full_imgs.append(im)

    # 시트 생성
    per = 24
    for k in range(0, len(all_crops), per):
        out = base / f"crops_sheet_{k//per+1:02d}.jpg"
        sheet(all_crops[k:k + per], out=out, labels=labels[k:k + per])
    if full_imgs:
        sheet(full_imgs[:12], cols=3, cell=320, out=base / "fullframes_sheet.jpg")

    with open(base / "detections.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()) if all_rows else ["idx"])
        w.writeheader(); w.writerows(all_rows)

    summary = {"stamp": stamp, "cameras": [c["cctvname"] for c in cams],
               "detections": len(all_rows),
               "crops": len(all_crops),
               "sheets": len(list(base.glob("crops_sheet_*.jpg"))),
               "gate": a.gate,
               "actions": {k: sum(1 for r in all_rows if r["action"] == k)
                           for k in ("CONFIRM_ON", "CONFIRM_OFF", "REVIEW", "HOLD", "REJECT")},
               "states": {k: sum(1 for r in all_rows if r["state"] == k)
                          for k in ("on", "off", "unknown")}}
    (base / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# 검토 요청 — 실제 ITS 판정 결과 ({stamp})

생성: {time.strftime('%Y-%m-%d %H:%M')} · 카메라 {len(cams)}대 · 검출 {len(all_rows)}건 · 게이트 {a.gate}px

## 무엇을 검토하나
1. `crops_sheet_*.jpg` 의 각 크롭(최대 24개씩)에 대해 다음 중 하나로 판정해 주세요.
   - `ON` (등화가 켜져 있음), `OFF` (등화가 꺼져 있음), `UNK` (판정 불가), `NOTCAR` (차량 아님)
2. 시스템 판정(`state`/`action`)과 다른 항목은 **틀린 것**으로 집계해 주세요.
3. `fullframes_sheet.jpg` 는 원본 프레임입니다. 화면에 보이는데 검출되지 않은 차량이 있으면
   **놓친 것(missed)** 으로 세어 주세요(대략적 개수로 충분).
4. `detections.csv` 에 전체 목록(번호·카메라·프레임·상태·행동·확률)이 있습니다.

## 답변 형식
- 요약: 검토 N건 / 맞음 M건 / 틀림 K건 / 판정불가 U건 / 차량아님 X건 / 놓친 차량 대략 Y대
- 틀린 사례: 번호와 이유(예: "#12 ON인데 시스템은 OFF")
- 놓친 사례: 프레임 번호와 위치 설명
- 결론: 이 카메라에서 시스템을 실제로 써도 되는지 (근거 1~2줄)

주의: 이 결과는 연구·검토용이며 단속 효력이 없습니다. 번호판은 마스킹되어 있습니다.
"""
    (base / "README_AUDIT.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("OUT", base)


if __name__ == "__main__":
    main()
