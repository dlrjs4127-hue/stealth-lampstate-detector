"""차량 크기 벽 실험 (E72) — 등화 판정 balanced accuracy vs 차량 폭(px)

보행자 실험(person_size_wall.py)과 같은 프로토콜을 기존 대응쌍(628쌍)에 적용한다.
  - 각 쌍 이미지(차량 크롭)를 목표 폭 W로 축소하고 256x256 캔버스에 배치
  - 동일 모델(CNN·대비·스택)로 p_on 계산
  - ON/OFF 쌍 단위 balanced accuracy, 95% CI는 쌍 단위 부트스트랩

산출물
  results/size_wall_vehicle.json
  report/figs/fig18_vehicle_wall.png
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
PAIR = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4\data\synthesis\paired_night_aug_v1\run_20261103_v1")
RES = ROOT / "results"
FIG = ROOT / "report" / "figs"
WIDTHS = [None, 48, 32, 24, 16, 10]
CANVAS = 256


def shrink(img: np.ndarray, width: int) -> np.ndarray:
    """센서 해상도 손실만 모사: 목표 폭으로 줄였다가 원래 크기로 되돌린다(패딩 없음)."""
    h, w = img.shape[:2]
    if width is None or width >= w:
        return img
    s = width / w
    tmp = cv2.resize(img, (max(2, width), max(2, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    return cv2.resize(tmp, (w, h), interpolation=cv2.INTER_LINEAR)


def shrink_pad(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = width / w
    nh, nw = max(2, int(round(h * s))), max(2, width)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    oy = (CANVAS - nh) // 2
    ox = (CANVAS - nw) // 2
    y0, x0 = max(0, oy), max(0, ox)
    ch = min(nh, CANVAS - y0)
    cw = min(nw, CANVAS - x0)
    canvas[y0:y0 + ch, x0:x0 + cw] = small[:ch, :cw]
    return canvas


def boot(vals: list[float], n=2000, seed=0):
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    m = []
    k = len(vals)
    for _ in range(n):
        m.append(sum(vals[rng.randrange(k)] for _ in range(k)) / k)
    m.sort()
    return (round(m[int(0.025 * n)], 3), round(m[int(0.975 * n) - 1], 3))


def bal_acc(row_preds, label):
    tp = sum(1 for (p, y) in row_preds if y == 1 and p == 1)
    fn = sum(1 for (p, y) in row_preds if y == 1 and p == 0)
    tn = sum(1 for (p, y) in row_preds if y == 0 and p == 0)
    fp = sum(1 for (p, y) in row_preds if y == 0 and p == 1)
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return (tpr + tnr) / 2, tpr, tnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all")
    a = ap.parse_args()

    from stealth_lamp_watch import LampCNN
    from state_models import ContrastState, StackState

    cnn = LampCNN(ROOT / "models" / "lamp_cnn_96.onnx")
    con = ContrastState()
    st = StackState()

    rows = list(csv.DictReader((PAIR / "AUGMENTED_PAIRS.csv").open(encoding="utf-8-sig")))
    rows = [r for r in rows if a.split == "all" or r.get("split") == a.split]
    print("pairs", len(rows), flush=True)

    out_rows = []
    for W in WIDTHS:
        per_pair = []
        preds = []
        for r in rows:
            on = cv2.imdecode(np.fromfile(str(PAIR / "images" / Path(r["on_image_relpath"]).name), np.uint8), cv2.IMREAD_COLOR)
            off = cv2.imdecode(np.fromfile(str(PAIR / "images" / Path(r["off_image_relpath"]).name), np.uint8), cv2.IMREAD_COLOR)
            if on is None or off is None:
                continue
            scores = []
            for img in (on, off):
                c = shrink(img, W)
                p_cnn = float(cnn.p_on(c))
                p_con = float(con.p_on(c))
                scores.append(float(st.p_on(p_cnn, p_con)))
            pred_on = 1 if scores[0] >= 0.5 else 0
            pred_off = 1 if scores[1] >= 0.5 else 0
            preds.append((pred_on, 1))
            preds.append((pred_off, 0))
            per_pair.append(1.0 if (pred_on == 1 and pred_off == 0) else 0.0)
        ba, tpr, tnr = bal_acc(preds, 1)
        lo, hi = boot(per_pair)
        out_rows.append({"width_px": W if W else "native", "balanced": round(ba, 3), "on_recall": round(tpr, 3),
                         "off_recall": round(tnr, 3), "pair_acc": round(sum(per_pair) / max(len(per_pair), 1), 3),
                         "ci_low": lo, "ci_high": hi, "pairs": len(per_pair)})
        print(out_rows[-1], flush=True)

    RES.mkdir(exist_ok=True)
    (RES / "size_wall_vehicle.json").write_text(json.dumps(
        {"split": a.split, "widths": WIDTHS, "canvas": CANVAS, "rows": out_rows},
        ensure_ascii=False, indent=2), encoding="utf-8")

    FIG.mkdir(parents=True, exist_ok=True)
    canvas = np.full((340, 560, 3), 255, np.uint8)
    xs = [int(60 + i * 90) for i in range(len(WIDTHS))]
    cv2.line(canvas, (60, 40), (60, 290), (0, 0, 0), 1)
    cv2.line(canvas, (60, 290), (540, 290), (0, 0, 0), 1)
    for v in (0.5, 0.75, 1.0):
        y = int(290 - (v - 0.4) / 0.6 * 250)
        cv2.line(canvas, (56, y), (540, y), (225, 225, 225), 1)
        cv2.putText(canvas, f"{v:.2f}", (16, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
    pts = []
    for x, r in zip(xs, out_rows):
        y = int(290 - (r["balanced"] - 0.4) / 0.6 * 250)
        pts.append((x, y))
        cv2.putText(canvas, str(r["width_px"]), (x - 8, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
        cv2.putText(canvas, f"{r['balanced']:.2f}", (x - 12, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)
    for p1, p2 in zip(pts, pts[1:]):
        cv2.line(canvas, p1, p2, (20, 20, 20), 2)
    for p in pts:
        cv2.circle(canvas, p, 3, (20, 20, 20), -1)
    cv2.putText(canvas, "vehicle width (px)", (240, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(canvas, "balanced acc", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(canvas, "lamp state (stack), synthetic night pairs", (250, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
    cv2.imencode(".png", canvas)[1].tofile(str(FIG / "fig18_vehicle_wall.png"))
    print("saved", FIG / "fig18_vehicle_wall.png", flush=True)


if __name__ == "__main__":
    main()
