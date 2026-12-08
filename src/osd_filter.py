"""정적 OSD 마스크로 후보 오탐 줄이기 (E75)

ITS 스트림에는 카메라명·시각·거리 같은 문자가 화면에 구워져 있다(OSD).
이 문자는 (a) 프레임 간 거의 변하지 않고 (b) 밝은 흰색이라
차량 램프·표지판 후보로 계속 올라온다. 검수 시트에서 확인된 최대 오탐원이다.

방법
  같은 카메라의 프레임 20장에서 시간축 표준편차를 구해
  'std < 3 이고 평균 밝기 > 170' 인 화소를 OSD 후보로 잡는다.
  후보 박스 안에서 이 화소가 차지하는 비율을 재고, 임계값 이상이면 버린다.

사용
  python src/osd_filter.py --runs 20261208_1910,20261208_2040,20261208_2056
산출물
  results/osd_filter.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUNS = ROOT / "runs_anomaly"
RES = ROOT / "results"


def read_frame(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def osd_mask(frames: list[Path]) -> np.ndarray | None:
    sample = frames[:: max(1, len(frames) // 20)][:20]
    imgs = [read_frame(p) for p in sample]
    imgs = [i for i in imgs if i is not None]
    if len(imgs) < 4:
        return None
    stack = np.stack(imgs).astype(np.float32)
    std = stack.std(axis=0)
    mean = stack.mean(axis=0)
    mask = ((std < 3.0) & (mean > 170)).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    return mask


def box_share(mask: np.ndarray, box: str) -> float:
    x1, y1, x2, y2 = [int(v) for v in box.strip("[]").split(",")]
    h, w = mask.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    sub = mask[y1:y2, x1:x2]
    return float(sub.mean() / 255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--thr", type=float, default=0.35)
    a = ap.parse_args()

    runs = ([RUNS / r.strip() for r in a.runs.split(",") if r.strip()] if a.runs
            else [d for d in sorted(RUNS.iterdir())
                  if d.is_dir() and (d / "events.csv").exists() and d.name.startswith("2026")
                  and int(d.name.split("_")[1][:2]) >= 18])

    per_kind = defaultdict(lambda: {"total": 0, "dropped": 0})
    per_cam = defaultdict(lambda: {"total": 0, "dropped": 0, "mask_px": 0})
    shares = []

    for d in runs:
        ev = list(csv.DictReader((d / "events.csv").open(encoding="utf-8-sig")))
        if not ev:
            continue
        by_cam = defaultdict(list)
        for r in ev:
            by_cam[Path(r["crop"]).parent.name].append(r)
        for camdir, rows in by_cam.items():
            fr_dir = d / "frames" / camdir
            frames = sorted(fr_dir.glob("f_*.png")) if fr_dir.exists() else []
            mask = osd_mask(frames) if frames else None
            if mask is None:
                continue
            per_cam[camdir]["mask_px"] = int((mask > 0).sum())
            for r in rows:
                s = box_share(mask, r["box"])
                shares.append(s)
                k = r["kind"]
                per_kind[k]["total"] += 1
                per_cam[camdir]["total"] += 1
                if s >= a.thr:
                    per_kind[k]["dropped"] += 1
                    per_cam[camdir]["dropped"] += 1

    out = {
        "runs": [d.name for d in runs],
        "thr": a.thr,
        "per_kind": {k: dict(v) for k, v in per_kind.items()},
        "per_cam": {k: dict(v) for k, v in per_cam.items()},
        "share_mean": round(float(np.mean(shares)), 3) if shares else None,
        "share_p90": round(float(np.percentile(shares, 90)), 3) if shares else None,
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "osd_filter.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["per_kind"], ensure_ascii=False))
    print("cameras", len(per_cam), "mean share", out["share_mean"], "p90", out["share_p90"])


if __name__ == "__main__":
    main()
