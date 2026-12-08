"""야간 후보 검수 결과 집계 + 그림 생성 (E76)

candidate_audit.py 로 만든 시트를 사람이 보고 라벨을 적은 결과(아래 LABELS)를
집계해 results/night_audit.json 과 report/figs/fig19_night_audit.png 를 만든다.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
AUD = ROOT / "runs_anomaly" / "_audit"
RES = ROOT / "results"
FIGS = ROOT / "report" / "figs"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 시트를 보고 직접 적은 라벨 (59 LAMP_OFF / 5 PERSON / 16 ROAD_OBJECT)
LABELS = {
    "LAMP_OFF": (
        ["점등", "오탐", "점등", "OSD", "OSD", "OSD", "오탐", "불가", "점등", "점등", "점등", "점등",
         "점등", "점등", "점등", "불가", "오탐", "오탐", "점등", "오탐", "오탐", "점등", "점등", "점등",
         "OSD", "오탐", "점등", "점등", "점등", "점등", "점등", "점등", "OSD", "점등", "오탐", "점등",
         "점등", "OSD", "오탐", "OSD", "점등", "오탐", "점등", "OSD", "오탐", "오탐", "점등", "오탐",
         "점등", "오탐", "오탐", "불가", "OSD", "OSD", "OSD", "OSD", "점등", "점등", "점등"]
    ),
    "PERSON": ["OSD", "오탐", "구조물", "구조물", "오탐"],
    "ROAD_OBJECT": ["OSD", "구조물", "구조물", "구조물", "구조물", "OSD", "OSD", "불가",
                    "OSD", "OSD", "OSD", "OSD", "OSD", "OSD", "차량적재물", "불가"],
}

CATS = ["점등", "오탐", "OSD", "구조물", "차량적재물", "불가", "소등"]
CAT_KR = {"점등": "등화 켜진 차량", "오탐": "빈 노면·반사", "OSD": "OSD 문자·화살표",
          "구조물": "도로 구조물", "차량적재물": "차량 적재물", "불가": "판단 불가",
          "소등": "등화 미점등(실제)"}


def main():
    out, counts = {}, {}
    for kind, labels in LABELS.items():
        c = {k: labels.count(k) for k in CATS if labels.count(k)}
        out[kind] = {"n": len(labels), "counts": c}
        counts[kind] = c
    RES.mkdir(exist_ok=True)
    (RES / "night_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))

    # 그림: 유형별 라벨 분포 (가로 누적 막대)
    kinds = list(LABELS)
    fig, ax = plt.subplots(figsize=(8.2, 2.5), dpi=200)
    colors = {"점등": "#c9d8ea", "오탐": "#e8e8e8", "OSD": "#f0c9a8",
              "구조물": "#cdb4d8", "차량적재물": "#b7d8b0", "불가": "#9e9e9e", "소등": "#d24b4b"}
    for i, k in enumerate(kinds):
        left, n = 0, out[k]["n"]
        for cat in CATS:
            v = counts[k].get(cat, 0)
            if not v:
                continue
            ax.barh(i, v, left=left, color=colors[cat], edgecolor="white", height=0.55)
            if v / n > 0.07:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=7.5)
            left += v
        ax.text(n + 0.6, i, f"n={n}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(kinds)))
    ax.set_yticklabels(["등화 미점등 후보", "보행자 후보", "도로 물체 후보"], fontsize=8)
    ax.set_xlabel("후보 건수", fontsize=8)
    ax.tick_params(labelsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in CATS if c in
               {k for kk in counts for k in counts[kk]}]
    labels = [CAT_KR[c] for c in CATS if c in {k for kk in counts for k in counts[kk]}]
    ax.legend(handles, labels, fontsize=6.8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.42),
              frameon=False)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig19_night_audit.png", bbox_inches="tight")
    print("fig", FIGS / "fig19_night_audit.png")


if __name__ == "__main__":
    main()
