"""실제 ITS 라벨링 평가셋 구성 (E43)

지금까지 실제 ITS에는 정답 라벨이 없어 '정확도'를 말할 수 없었다.
여기서는 카메라 4대·크기 3구간에서 층화 표본 96건을 뽑아, 사람이 라벨링할 수 있는 시트와
모델 예측을 함께 저장한다. 라벨을 채우면 곧바로 정확도·커버리지를 계산할 수 있다.

출력
  runs_audit/<stamp>/eval_crops/NNN.jpg     (마스킹 없는 원본 크롭)
  runs_audit/<stamp>/labels.csv             (human_label 비어 있음)
  runs_audit/<stamp>/eval_sheet_1.jpg ...   (24개씩, 번호·폭·모델판정 표기)
"""
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import lamp_features as L
from state_models import StackState, ContrastState, state_from_prob
from stealth_lamp_watch import LampCNN

AUD = ROOT / "runs_audit" / "20261206_2221"
OUT = AUD / "eval_crops"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    rows = list(csv.DictReader(open(AUD / "detections.csv", encoding="utf-8-sig")))
    def safe(name):
        return "".join(ch if ch.isalnum() else "_" for ch in name)[:40]

    frames_by_cam = {d.name: sorted(d.glob("f_*.png")) for d in (AUD / "frames").iterdir() if d.is_dir()}

    def find_frames(camera):
        return frames_by_cam.get(safe(camera), [])

    def box(r):
        return [int(v) for v in r["box"].strip("[]").split(",")]

    # 층화: 카메라별 폭 구간에서 균등 추출
    buckets = {"big": (60, 999), "mid": (45, 60), "small": (0, 45)}
    picked = []
    for cam in sorted({r["camera"] for r in rows}):
        sub = [r for r in rows if r["camera"] == cam]
        for name, (lo, hi) in buckets.items():
            cand = [r for r in sub if lo <= (box(r)[2] - box(r)[0]) < hi]
            step = max(1, len(cand) // 8)
            picked.extend(cand[::step][:8])

    st = StackState(); ct = ContrastState(); cnn = LampCNN(str(ROOT / "models" / "lamp_cnn_96.onnx"))
    out_rows, crops, labels = [], [], []
    for i, r in enumerate(picked):
        frames = find_frames(r["camera"])
        fi = int(r["frame"])
        if fi >= len(frames):
            continue
        img = L.read_image(frames[fi])
        if img is None:
            continue
        b = box(r)
        pad = int(0.25 * max(b[2] - b[0], b[3] - b[1]))
        H, W = img.shape[:2]
        crop = img[max(0, b[1] - pad):min(H, b[3] + pad), max(0, b[0] - pad):min(W, b[2] + pad)]
        if crop.size == 0:
            continue
        f = L.lamp_features(crop)
        if f is None:
            continue
        fp, fpn, _ = L.front_lamp_pair(crop)
        f["front_pair"] = fp
        rule, score, why = L.decide(f, view="auto")
        p_cnn = cnn.p_on(crop)
        p_con = ct.p_on(crop)
        p_stack = st.p_on(p_cnn, p_con)
        state = state_from_prob(p_stack)
        name = f"{i+1:03d}.jpg"
        cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(OUT / name))
        crops.append(crop)
        labels.append(f"#{i+1} w{int(b[2]-b[0])} {state[:3]}")
        out_rows.append({"idx": i + 1, "camera": r["camera"], "frame": fi, "box": "|".join(map(str, b)),
                         "width": b[2] - b[0], "rule": rule, "front_pair": int(fp),
                         "p_cnn": round(p_cnn, 3), "p_contrast": round(p_con, 3),
                         "p_stack": round(p_stack, 3), "model_state": state,
                         "crop": f"eval_crops/{name}", "human_label": ""})

    with open(AUD / "labels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)

    # 시트 4장 (24개씩)
    per = 24
    for k in range(0, len(crops), per):
        chunk = crops[k:k + per]
        rowsn = math.ceil(len(chunk) / 6)
        canvas = np.full((rowsn * 172, 6 * 158, 3), 255, np.uint8)
        for j, im in enumerate(chunk):
            rr, cc = divmod(j, 6)
            t = cv2.resize(im, (150, 150), interpolation=cv2.INTER_NEAREST)
            y0 = rr * 172 + 20; x0 = cc * 158 + 4
            canvas[y0:y0 + 150, x0:x0 + 150] = t
            cv2.putText(canvas, labels[k + j], (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
            str(AUD / f"eval_sheet_{k//per+1}.jpg"))
    print(json.dumps({"sampled": len(out_rows), "sheets": math.ceil(len(crops)/per),
                      "by_width": {k: sum(1 for r in out_rows if lo <= r["width"] < hi)
                                   for k, (lo, hi) in buckets.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
