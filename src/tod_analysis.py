"""시간대별 관측 가능성 지도 (E40)

지금까지 관측성은 카메라 공간 축만 봤다. 시간 축을 추가하면 '언제 판정이 가능한가'가 나온다.
수집 세트 71개(2026-11~12, 19시~05시)에서 카메라당 1프레임을 표본해 시간대별로 집계한다.

출력: results/tod_observability.json, report/figs/fig11_tod.png
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from stealth_lamp_watch import OnnxDetector

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
FIG = ROOT / "report" / "figs"
ITS = Path(r"D:\Cache\its_night")


def main(limit_sets=0):
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    sets = sorted([d for d in ITS.iterdir() if d.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}_\d{4}", d.name)])
    if limit_sets:
        sets = sets[-limit_sets:]
    rows = []
    for s in sets:
        day, hm = s.name.split("_")
        hour = int(hm[:2])
        widths, judge = [], 0
        for cam in sorted([p for p in s.iterdir() if p.is_dir()]):
            frames = sorted([p for p in cam.glob("*.png")])[:1]
            for p in frames:
                img = L.read_image(p)
                if img is None:
                    continue
                for d in det(img):
                    w = d["box"][2] - d["box"][0]
                    widths.append(w)
                    if w >= 60:
                        judge += 1
        if not widths:
            rows.append({"set": s.name, "hour": hour, "vehicles": 0, "judgeable": 0,
                         "judgeable_ratio": 0.0, "width_p50": 0.0})
            continue
        rows.append({"set": s.name, "hour": hour, "vehicles": len(widths), "judgeable": judge,
                     "judgeable_ratio": round(judge / len(widths), 4),
                     "width_p50": round(float(np.percentile(widths, 50)), 1)})
        print(s.name, rows[-1]["vehicles"], rows[-1]["judgeable_ratio"], flush=True)

    by_hour = defaultdict(lambda: {"sets": 0, "vehicles": 0, "judgeable": 0})
    for r in rows:
        h = by_hour[r["hour"]]
        h["sets"] += 1; h["vehicles"] += r["vehicles"]; h["judgeable"] += r["judgeable"]
    summary = {str(k): {"sets": v["sets"], "vehicles": v["vehicles"], "judgeable": v["judgeable"],
                        "judgeable_ratio": round(v["judgeable"] / max(1, v["vehicles"]), 4)}
               for k, v in sorted(by_hour.items())}
    out = {"sets_total": len(rows), "by_hour": summary, "rows": rows}
    RES.joinpath("tod_observability.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = "Malgun Gothic"
        hours = sorted(int(k) for k in summary)
        vals = [summary[str(h)]["judgeable_ratio"] * 100 for h in hours]
        veh = [summary[str(h)]["vehicles"] for h in hours]
        fig, ax = plt.subplots(figsize=(6.6, 3.4))
        ax.bar([str(h) for h in hours], vals, color="#3f6fa8")
        ax.set_xlabel("수집 시각(시)", fontsize=9)
        ax.set_ylabel("판정 가능 차량 비율 (%)", fontsize=9)
        ax.set_title("시간대별 관측 가능성 (세트 71개 표본)", fontsize=10)
        for i, (v, n) in enumerate(zip(vals, veh)):
            ax.text(i, v + 0.2, f"{v:.1f}%\n({n}대)", ha="center", fontsize=7)
        ax.set_ylim(0, max(vals + [1]) * 1.35)
        fig.tight_layout(); fig.savefig(FIG / "fig11_tod.png", dpi=220); plt.close(fig)
    except Exception as e:
        print("fig skip", e)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
