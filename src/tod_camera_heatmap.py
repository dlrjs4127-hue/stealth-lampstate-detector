"""시간대 × 카메라 관측 가능성 히트맵 (E56)

질문: "어느 카메라를, 몇 시에 쓰면 되는가?"
방법: 수집 세트 71개의 카메라별 프레임 1장을 표본해 판정가능(폭≥60px) 비율을 계산 → 히트맵
출력: results/tod_camera_heatmap.json, report/figs/fig12_heatmap.png
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from stealth_lamp_watch import OnnxDetector

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
ITS = Path(r"D:\Cache\its_night")
RES = ROOT / "results"
FIG = ROOT / "report" / "figs"


def main():
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    sets = sorted([d for d in ITS.iterdir() if d.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}_\d{4}", d.name)])
    cells = {}     # (camera, hour) -> [judged, total]
    for s in sets:
        hour = int(s.name.split("_")[1][:2])
        for cam in sorted([p for p in s.iterdir() if p.is_dir()]):
            frames = sorted(cam.glob("*.png"))[:1]
            if not frames:
                continue
            img = L.read_image(frames[0])
            if img is None:
                continue
            judged = total = 0
            for d in det(img):
                total += 1
                if d["box"][2] - d["box"][0] >= 60:
                    judged += 1
            c = cells.setdefault((cam.name, hour), [0, 0])
            c[0] += judged; c[1] += total

    cams = sorted({k[0] for k in cells})
    hours = sorted({k[1] for k in cells})
    mat = np.zeros((len(cams), len(hours)))
    cnt = np.zeros((len(cams), len(hours)), int)
    for (cam, h), (j, t) in cells.items():
        i = cams.index(cam); k = hours.index(h)
        mat[i, k] = j / t if t else 0.0
        cnt[i, k] = t

    out = {"cameras": cams, "hours": hours,
           "ratio": [[round(float(v), 3) for v in row] for row in mat],
           "samples": cnt.tolist(),
           "best": sorted([{"camera": cams[i], "hour": hours[k], "ratio": round(float(mat[i, k]), 3),
                            "samples": int(cnt[i, k])}
                           for i in range(len(cams)) for k in range(len(hours))],
                          key=lambda x: -x["ratio"])[:5]}
    RES.joinpath("tod_camera_heatmap.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = "Malgun Gothic"
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        im = ax.imshow(mat * 100, cmap="YlGnBu", vmin=0, vmax=max(20, float(mat.max() * 100)))
        ax.set_xticks(range(len(hours))); ax.set_xticklabels([f"{h}시" for h in hours], fontsize=8)
        ax.set_yticks(range(len(cams)))
        ax.set_yticklabels([c.replace("[", "").replace("]", "")[:16] for c in cams], fontsize=7)
        for i in range(len(cams)):
            for k in range(len(hours)):
                v = mat[i, k] * 100
                if cnt[i, k]:
                    ax.text(k, i, f"{v:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if v > 10 else "#333")
        fig.colorbar(im, ax=ax, label="판정 가능 차량 비율(%)", shrink=0.8)
        ax.set_title("시간대 × 카메라 판정 가능 비율 (표본: 세트 71개)", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / "fig12_heatmap.png", dpi=220); plt.close(fig)
    except Exception as e:
        print("fig skip", e)
    print(json.dumps({"cameras": len(cams), "hours": hours, "best": out["best"][:3]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
