"""데이터 감사 시각 확인용 콘택트시트 2종

1) 무작위 쌍 12개 (test 분할) — 데이터의 전형적 모습
2) 램프 통제쌍 8쌍 — 주어진 박스와 실제 변경 영역
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np

import lamp_features as L
from final_pair_eval_io import load_pairs, BAL_DIR

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
FIG = ROOT / "report" / "figs"


def build_random(n=12):
    items = [i for i in load_pairs() if i["split"] == "test"]
    random.seed(7)
    sel = random.sample(items, n)
    tiles = []
    for it in sel:
        a, b = L.read_image(it["off"]), L.read_image(it["on"])
        if a is None or b is None:
            continue
        h = 120
        a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_NEAREST)
        b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h), interpolation=cv2.INTER_NEAREST)
        w = max(a.shape[1], b.shape[1])
        pa = np.full((h, w, 3), 255, np.uint8); pa[:, :a.shape[1]] = a
        pb = np.full((h, w, 3), 255, np.uint8); pb[:, :b.shape[1]] = b
        tile = np.hstack([pa, np.full((h, 4, 3), 255, np.uint8), pb])
        cv2.putText(tile, "OFF", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1, cv2.LINE_AA)
        cv2.putText(tile, "ON", (pa.shape[1] + 7, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 0), 1,
                    cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    W = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
    cv2.imencode(".jpg", np.vstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
        str(FIG / "audit_random_pairs.jpg"))


def build_control(n=8):
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    tiles = []
    for it in man["items"][:n]:
        a = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_off.png")
        b = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_on.png")
        if a is None or b is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in it["box"]]
        for img in (a, b):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        h = 130
        a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
        b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
        tile = np.hstack([a, np.full((h, 6, 3), 255, np.uint8), b])
        tiles.append(tile)
    if not tiles:
        return
    W = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
    cv2.imencode(".jpg", np.vstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
        str(FIG / "audit_control_pairs.jpg"))


if __name__ == "__main__":
    build_random(); build_control()
    print("done")
