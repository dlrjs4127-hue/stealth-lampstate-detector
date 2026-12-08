"""야간 후보 크롭 검수 시트 생성 (E74)

events.csv + crops 를 모아 유형별로 표본을 뽑고, 번호가 찍힌 격자 시트를 만든다.
사람이 시트를 보고 라벨(차량/구조물/오탐/사람)을 적으면 정밀도를 계산한다.

사용
  python src/candidate_audit.py --kind LAMP_OFF --per-cam 10 --cols 6
산출물
  runs_anomaly/_audit/sheet_<kind>_<i>.jpg
  runs_anomaly/_audit/index_<kind>.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
OUT = ROOT / "runs_anomaly" / "_audit"


def load_events(runs: list[Path]) -> list[dict]:
    rows = []
    for d in runs:
        f = d / "events.csv"
        if not f.exists():
            continue
        with f.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                r["_run"] = d.name
                r["_crop"] = str(d / r["crop"])
                r["_camdir"] = Path(r["crop"]).parent.name
                rows.append(r)
    return rows


def ctx_crop(row: dict, pad: float = 2.5, size: int = 200):
    """프레임에서 박스를 pad배로 확장해 잘라 문맥을 남긴다."""
    fr = ROOT / "runs_anomaly" / row["_run"] / "frames" / row["_camdir"] / f"f_{int(row['frame']):03d}.png"
    if not fr.exists():
        return None
    img = cv2.imdecode(np.fromfile(str(fr), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    x1, y1, x2, y2 = [int(v) for v in row["box"].strip("[]").split(",")]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max((x2 - x1) * pad, 60), max((y2 - y1) * pad, 60)
    a, b = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    c, d = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))
    if c - a < 8 or d - b < 8:
        return None
    return img[b:d, a:c]


def pick(rows: list[dict], per_cam: int) -> list[dict]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["camera"], []).append(r)
    out = []
    for cam, items in by.items():
        items.sort(key=lambda r: (r["_run"], int(r["frame"])))
        step = max(1, len(items) // per_cam)
        out.extend(items[::step][:per_cam])
    for i, r in enumerate(out):
        r["_idx"] = i
    return out


def sheet(rows: list[dict], cols: int, cell: int, tag: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    per = cols * 4
    for s in range(0, len(rows), per):
        chunk = rows[s:s + per]
        rows_n = (len(chunk) + cols - 1) // cols
        img = np.full((rows_n * (cell + 22), cols * cell, 3), 245, np.uint8)
        for i, r in enumerate(chunk):
            crop = ctx_crop(r)
            rr, cc = divmod(i, cols)
            y0, x0 = rr * (cell + 22), cc * cell
            if crop is not None:
                h, w = crop.shape[:2]
                sc = min(cell / max(w, 1), cell / max(h, 1))
                crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))))
                img[y0 + 18:y0 + 18 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
            cv2.putText(img, f"{r['_idx']}", (x0 + 3, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 220), 1, cv2.LINE_AA)
            cv2.rectangle(img, (x0, y0 + 18), (x0 + cell - 1, y0 + cell + 17), (200, 200, 200), 1)
        f = OUT / f"sheet_{tag}_{s // per}.jpg"
        cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(f))
        paths.append(f)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--per-cam", type=int, default=10)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--cell", type=int, default=170)
    a = ap.parse_args()

    runs = sorted([d for d in (ROOT / "runs_anomaly").iterdir()
                   if d.is_dir() and (d / "events.csv").exists() and d.name.startswith("2026")
                   and int(d.name.split("_")[1][:2]) >= 18])
    rows = [r for r in load_events(runs) if r["kind"] == a.kind]
    rows = pick(rows, a.per_cam)
    print("kind", a.kind, "runs", [d.name for d in runs], "sampled", len(rows))
    for p in sheet(rows, a.cols, a.cell, a.kind.lower()):
        print("sheet", p)

    idx = OUT / f"index_{a.kind}.json"
    idx.write_text(json.dumps([{k: r[k] for k in ("_idx", "camera", "kind", "conf", "box", "note", "_run")}
                               for r in rows], ensure_ascii=False, indent=1), encoding="utf-8")
    print("index", idx)


if __name__ == "__main__":
    main()
