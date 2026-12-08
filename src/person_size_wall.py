"""보행자 크기 벽 실험 (E71) — 야간 저해상도에서 사람이 몇 픽셀부터 보이는가

설계(통제실험):
  원본: ExDark People 클래스 주석 보유 이미지 (야간·저조도)
  조건: 사람 높이 120/80/60/40/30/20/12px  ×  밝기 원본(1.0)/저조도(0.45)
  방법: 사람만 잘라 붙이지 않고 장면 전체를 축소해 720x480 ITS 캔버스에 배치
        (자동 리사이즈로 축소 효과가 상쇄되지 않게 캔버스 크기를 고정)
  모델: 실제 ITS 실행과 동일한 COCO YOLOv8n 960px, conf 0.25, NMS 0.45
  지표: 재현율(IoU>=0.5), 이미지당 오탐(FP/img), 95% CI는 원본 이미지 단위 부트스트랩

산출물
  results/person_size_wall.json
  results/person_size_wall_rows.csv
  report/figs/fig17_person_wall.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(r"D:\Cache\exdark")
RES = ROOT / "results"
FIG = ROOT / "report" / "figs"

HEIGHTS = [60, 45, 32, 24, 18, 12]
BRIGHT = {"원본": 1.0, "저조도": 0.45}
CANVAS = (720, 480)


def load_gt(root: Path) -> dict[str, list]:
    """Groundtruth/*/*.txt → {이미지명: [(cls, l, t, w, h), ...]}"""
    out: dict[str, list] = {}
    ann = root / "ExDark_Annno" if (root / "ExDark_Annno").exists() else root / "Groundtruth"
    for f in ann.rglob("*.txt"):
        rows = []
        for line in f.read_text(errors="ignore").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            try:
                rows.append((p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4])))
            except ValueError:
                continue
        if rows:
            out[f.name.split('.')[0]] = rows
    return out


def find_image(name: str, root: Path) -> Path | None:
    img_root = root / "ExDark" if (root / "ExDark").exists() else root / "images"
    for p in img_root.rglob(f"{name}.*"):
        return p
    for p in root.rglob(f"{name}.jpg"):
        return p
    return None


def place(img: np.ndarray, scale: float, bright: float) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    if bright != 1.0:
        small = np.clip(small.astype(np.float32) * bright, 0, 255).astype(np.uint8)
    W, H = CANVAS
    canvas = np.zeros((H, W, 3), np.uint8)
    ox = (W - nw) // 2
    oy = (H - nh) // 2
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    cw = min(nw - sx0, W - dx0)
    ch = min(nh - sy0, H - dy0)
    if cw <= 0 or ch <= 0:
        return canvas, scale, ox, oy
    canvas[dy0:dy0 + ch, dx0:dx0 + cw] = small[sy0:sy0 + ch, sx0:sx0 + cw]
    return canvas, scale, ox, oy


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1)


def boot_ci(vals: list[float], n: int = 2000, seed: int = 0):
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    k = len(vals)
    for _ in range(n):
        means.append(sum(vals[rng.randrange(k)] for _ in range(k)) / k)
    means.sort()
    return (round(means[int(0.025 * n)], 3), round(means[int(0.975 * n) - 1], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=110)
    ap.add_argument("--min-gt-height", type=int, default=62)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    from night_anomaly import MultiDetector  # noqa: E402
    det = MultiDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", conf=a.conf)

    gt = load_gt(DATA)
    picks = []
    for name, rows in gt.items():
        people = [r for r in rows if r[0].lower() in ("people", "person")]
        if not people:
            continue
        if max(r[4] for r in people) < a.min_gt_height:
            continue
        p = find_image(name, DATA)
        if p is None:
            continue
        picks.append((name, p, people))
    random.Random(7).shuffle(picks)
    picks = picks[: a.max_images]
    print("candidates", len(picks), flush=True)
    if not picks:
        print("ExDark 이미지가 없습니다. D:\\Cache\\exdark\\images 확인", flush=True)
        return

    rows = []
    for H in HEIGHTS:
        for bname, bmul in BRIGHT.items():
            anchors, fps, allhit, allgt = [], [], 0, 0
            for name, path, people in picks:
                img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                anchor = max(people, key=lambda r: r[4])
                scale = H / anchor[4]
                canvas, s, ox, oy = place(img, scale, bmul)
                dets = [d for d in det(canvas) if d["cls"] == 0]
                abox = (max(0, anchor[1] * s + ox), max(0, anchor[2] * s + oy),
                        min(CANVAS[0], (anchor[1] + anchor[3]) * s + ox),
                        min(CANVAS[1], (anchor[2] + anchor[4]) * s + oy))
                hit = any(iou(tuple(d["box"]), abox) >= 0.5 for d in dets)
                anchors.append(1.0 if hit else 0.0)
                matched_any = 0
                for d in dets:
                    if any(iou(tuple(d["box"]), g) >= 0.5 for g in [
                            (max(0, r[1] * s + ox), max(0, r[2] * s + oy),
                             min(CANVAS[0], (r[1] + r[3]) * s + ox),
                             min(CANVAS[1], (r[2] + r[4]) * s + oy)) for r in people]):
                        matched_any += 1
                fp = len(dets) - matched_any
                fps.append(float(max(fp, 0)))
                gt_hit = sum(1 for r in people if any(iou(tuple(d["box"]), (
                    max(0, r[1] * s + ox), max(0, r[2] * s + oy),
                    min(CANVAS[0], (r[1] + r[3]) * s + ox),
                    min(CANVAS[1], (r[2] + r[4]) * s + oy))) >= 0.5 for d in dets))
                allhit += gt_hit
                allgt += len(people)
            rec = float(np.mean(anchors)) if anchors else 0.0
            lo, hi = boot_ci(anchors, seed=11)
            rows.append({"height_px": H, "bright": bname,
                         "recall": round(rec, 3), "ci_low": lo, "ci_high": hi,
                         "recall_all_gt": round(allhit / max(allgt, 1), 3),
                         "images": len(anchors), "gt_persons": allgt,
                         "fp_per_image": round(float(np.mean(fps)), 2)})
            print(rows[-1], flush=True)
    RES.mkdir(exist_ok=True)
    (RES / "person_size_wall.json").write_text(json.dumps(
        {"n_images": len(picks), "heights": HEIGHTS, "bright": BRIGHT,
         "conf": a.conf, "canvas": CANVAS, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    with (RES / "person_size_wall_rows.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 그림
    FIG.mkdir(parents=True, exist_ok=True)
    canvas = np.full((360, 620, 3), 255, np.uint8)
    def pt(h, r):
        x = 70 + (math.log(max(h, 8)) - math.log(8)) / (math.log(70) - math.log(8)) * 500
        y = 310 - r * 260
        return int(x), int(y)
    cv2.line(canvas, (70, 40), (70, 310), (0, 0, 0), 1)
    cv2.line(canvas, (70, 310), (600, 310), (0, 0, 0), 1)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        y = int(310 - v * 260)
        cv2.line(canvas, (66, y), (600, y), (225, 225, 225), 1)
        cv2.putText(canvas, f"{v:.2f}", (26, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
    for h in HEIGHTS:
        x, _ = pt(h, 0)
        cv2.putText(canvas, str(h), (x - 8, 328), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
    cv2.putText(canvas, "person height (px)", (280, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(canvas, "recall", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    for bname, color in (("원본", (30, 30, 30)), ("저조도", (30, 90, 200))):
        pts = [pt(r["height_px"], r["recall"]) for r in rows if r["bright"] == bname]
        for p1, p2 in zip(pts, pts[1:]):
            cv2.line(canvas, p1, p2, color, 2)
        for (x, y), r in zip(pts, [r for r in rows if r["bright"] == bname]):
            cv2.circle(canvas, (x, y), 3, color, -1)
            cv2.putText(canvas, f"{r['recall']:.2f}", (x - 12, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    cv2.putText(canvas, "ExDark night people, ExDark-scaled to ITS canvas", (300, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
    cv2.imencode(".png", canvas)[1].tofile(str(FIG / "fig17_person_wall.png"))
    print("saved", FIG / "fig17_person_wall.png", flush=True)


if __name__ == "__main__":
    main()
