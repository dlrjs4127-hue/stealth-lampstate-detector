"""OFF 판정 표본 콘택트시트 — 육안 정밀도 측정용

detections.jsonl 에서 state=off 인 사례를 무작위로 24개 골라, 차량 크롭을 2배 확대해 타일로 만든다.
각 타일에 순번과 (rule score, cnn p_on)을 적어 사람이 OFF/ON/판정불가를 적을 수 있게 한다.
"""
import glob
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

import lamp_features as L

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
FIG = ROOT / "report" / "figs"
RUNS = sorted(glob.glob(r"D:\Cache\stealth_w4\lab_*"))


def frame_of(run, idx):
    summ = json.loads((Path(run) / "summary.json").read_text(encoding="utf-8"))
    frames = sorted([p for p in Path(summ["input"]).rglob("*") if p.suffix.lower() in (".png", ".jpg")])
    if idx >= len(frames):
        return None
    return L.read_image(frames[idx])


def main(n=24, seed=3):
    pool = []
    for run in RUNS:
        p = Path(run) / "detections.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["state"] == "off":
                pool.append((run, d))
    print("off pool", len(pool))
    random.seed(seed)
    sel = random.sample(pool, min(n, len(pool)))
    tiles, meta = [], []
    for run, d in sel:
        img = frame_of(run, d["frame_index"])
        if img is None:
            continue
        x1, y1, x2, y2 = d["box"]
        pad = int(0.25 * max(x2 - x1, y2 - y1))
        H, W = img.shape[:2]
        c = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
        if c.size == 0:
            continue
        scale = max(2.0, 110 / max(1, c.shape[1]))
        c = cv2.resize(c, (int(c.shape[1] * scale), int(c.shape[0] * scale)),
                       interpolation=cv2.INTER_NEAREST)
        h, w = c.shape[:2]
        tile = np.full((h + 16, max(w, 120), 3), 255, np.uint8)
        tile[16:16 + h, :w] = c
        cv2.putText(tile, f"#{len(tiles)+1}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1,
                    cv2.LINE_AA)
        tiles.append(tile)
        meta.append({"n": len(tiles), "run": Path(run).name, "frame": d["frame_index"],
                     "box": d["box"], "score": d["score"], "p_on": d.get("p_on"),
                     "w": x2 - x1})
    if not tiles:
        print("no tiles")
        return
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    W = max(t.shape[1] for t in tiles) + 8
    H = max(t.shape[0] for t in tiles) + 8
    sheet = np.full((rows * H, cols * W, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * H:r * H + t.shape[0], c * W:c * W + t.shape[1]] = t
    cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 94])[1].tofile(
        str(FIG / "off_precision_sheet.jpg"))
    (ROOT / "results" / "off_sheet_index.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("tiles", len(tiles))


if __name__ == "__main__":
    main()
