"""야간 14대 카메라 관측성 + 시간 일관성 분석 (E78)

1) 카메라별 야간 지표: 프레임 수, 검출/프레임, 후보/프레임, 밝기·대비 중앙값
2) 시간 일관성: 같은 카메라·같은 유형의 후보 상자가 연속 프레임에서 IoU 0.3 이상으로
   이어지는 구간(트랙)을 만들고, 3프레임 이상 유지된 트랙만 '지속 후보'로 센다.
   1프레임만 튀는 후보가 얼마나 되는지가 검토 부담의 핵심이다.

사용
  python src/night_temporal.py
산출물
  results/night_temporal.json
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUNS = ROOT / "runs_anomaly"
RES = ROOT / "results"


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def box(s: str):
    return tuple(int(v) for v in s.strip("[]").split(","))


def main():
    cams: dict[str, dict] = {}
    tracks_by_kind: dict[str, list[int]] = defaultdict(list)
    total_by_kind = defaultdict(int)
    kept_by_kind = defaultdict(int)

    from datetime import datetime as _dt
    now = _dt.now()
    runs = []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or not (d / "events.csv").exists() or not d.name.startswith("2026"):
            continue
        try:
            stamp = _dt.strptime(d.name[:13], "%Y%m%d_%H%M")
        except ValueError:
            continue
        age = (now - stamp).total_seconds()
        if 0 <= age <= 14 * 3600:
            runs.append(d)

    kept_events: list[dict] = []
    for d in runs:
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        for cam, c in (s.get("per_camera") or {}).items():
            q = (s.get("quality") or {}).get(cam, {})
            e = cams.setdefault(cam, {"runs": 0, "frames": 0, "det": 0, "lamp": 0, "person": 0,
                                     "object": 0, "lum": [], "contrast": [], "cand": 0, "kept": 0})
            e["runs"] += 1
            e["frames"] += c.get("frames", 0)
            e["det"] += c.get("det", 0)
            e["lamp"] += c.get("lamp_off", 0)
            e["person"] += c.get("person", 0)
            e["object"] += c.get("object", 0)
            if q.get("lum_med") is not None:
                e["lum"].append(q["lum_med"])
            if q.get("contrast_med") is not None:
                e["contrast"].append(q["contrast_med"])

        # 시간 일관성: 카메라·유형별로 프레임 순서대로 상자를 이어 붙인다
        ev = list(csv.DictReader((d / "events.csv").open(encoding="utf-8-sig")))
        by = defaultdict(list)
        for r in ev:
            by[(r["camera"], r["kind"])].append((int(r["frame"]), box(r["box"])))
            total_by_kind[r["kind"]] += 1
            cams[r["camera"]]["cand"] += 1
        for (cam, kind), items in by.items():
            items.sort()
            open_tracks: list[list] = []
            for fr, bx in items:
                matched = False
                for tk in open_tracks:
                    last_fr, last_bx, n = tk[-1]
                    if fr - last_fr <= 2 and iou(bx, last_bx) >= 0.3:
                        tk.append((fr, bx, n + 1))
                        matched = True
                        break
                if not matched:
                    open_tracks.append([(fr, bx, 1)])
            for tk in open_tracks:
                n = tk[-1][2]
                tracks_by_kind[kind].append(n)
                if n >= 3:
                    kept_by_kind[kind] += sum(1 for _ in tk)
                    cams[cam]["kept"] += len(tk)
                    for (fr, bx, _n) in tk:
                        kept_events.append({"run": d.name, "camera": cam, "kind": kind,
                                            "frame": fr, "box": list(bx)})

    out = {
        "runs": [d.name for d in runs],
        "cameras": {k: {kk: (round(sum(vv) / len(vv), 1) if isinstance(vv, list) and vv else vv)
                        for kk, vv in v.items()} for k, v in cams.items()},
        "candidates": dict(total_by_kind),
        "kept_ge3": dict(kept_by_kind),
        "kept_events": kept_events,
        "track_len_hist": {k: {str(n): v.count(n) for n in sorted(set(v))}
                           for k, v in tracks_by_kind.items()},
    }
    RES.mkdir(exist_ok=True)
    (RES / "night_temporal.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print("candidates", dict(total_by_kind))
    print("kept>=3frames", dict(kept_by_kind))
    tot = sum(total_by_kind.values())
    kept = sum(kept_by_kind.values())
    print(f"total {tot} -> kept {kept} ({kept / max(tot,1):.1%})")
    for k, v in out["cameras"].items():
        print(f"{k[:28]:30s} frames {v['frames']:5d} det {v['det']:6d} cand {v['cand']:4d} "
              f"kept {v['kept']:3d} lum {v['lum']} contrast {v['contrast']}")


if __name__ == "__main__":
    main()
