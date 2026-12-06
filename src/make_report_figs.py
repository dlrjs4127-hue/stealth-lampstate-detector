"""보고서 그림 생성: 파이프라인 도식, 판정 예시, 결과 막대그래프, ITS 분포

출력: report/figs/*.png
"""
import glob
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import lamp_features as L

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
FIG = ROOT / "report" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    blocks = [
        (0.15, "① 차량 검출\n(YOLO ONNX 960)", "#dce9f7"),
        (2.15, "② 등화 증거 추출\n붉은 등·흰 점광·화질", "#e6f2dc"),
        (4.15, "③ 규칙 판정\nON / OFF / UNKNOWN", "#fdf0d5"),
        (6.15, "④ 보조 CNN\n(96×96, UNKNOWN만)", "#f3e1f0"),
        (8.05, "⑤ 추적·이벤트\nEWMA·히스테리시스", "#e9e4f5"),
    ]
    for x, text, color in blocks:
        ax.add_patch(FancyBboxPatch((x, 0.85), 1.75, 1.25, boxstyle="round,pad=0.06",
                                    fc=color, ec="#5b6570", lw=1.2))
        ax.text(x + 0.875, 1.47, text, ha="center", va="center", fontsize=9.2)
    for x in (1.95, 3.95, 5.95, 7.95):
        ax.add_patch(FancyArrowPatch((x, 1.47), (x + 0.18, 1.47), arrowstyle="-|>",
                                     mutation_scale=12, color="#5b6570"))
    ax.text(5.0, 0.35, "출력: 판정 프레임 · events.jsonl · summary.json · report.html (전 과정 CPU 약 270ms/프레임)",
            ha="center", fontsize=9, color="#444")
    fig.tight_layout(); fig.savefig(FIG / "fig1_pipeline.png", dpi=220); plt.close(fig)


def fig_pairs():
    """가로 한 줄: 대표 4쌍을 (OFF, ON) 짝으로 나란히. 램프 증거가 있는 쌍만 고른다."""
    base = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4\data\synthesis"
                r"\paired_night_aug_v1\run_20261103_v1\images")
    on_files = sorted(glob.glob(str(base / "*_on.png")))
    tiles = []
    for f in on_files:
        if len(tiles) >= 4:
            break
        off = f.replace("_on.png", "_off.png")
        a = L.read_image(f); b = L.read_image(off)
        if a is None or b is None:
            continue
        fa = L.lamp_features(a)
        fb = L.lamp_features(b)
        if fa is None or fb is None or fa["area"] < 3000:
            continue
        # 붉은 후미등 증거가 뚜렷한(ON 우세) 쌍만 대표 예시로 사용
        if fb["lower_red_ratio"] < 0.02:
            continue
        if fb["bright_frac"] > 0.08:      # 자막·과노출 장면 제외
            continue
        h = 132
        a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
        b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
        w = max(a.shape[1], b.shape[1])
        row = []
        for img, lab in ((a, "OFF"), (b, "ON")):
            tile = np.full((h, w, 3), 255, np.uint8)
            tile[:, :img.shape[1]] = img
            row.append(tile)
        pair = np.hstack([row[0], np.full((h, 6, 3), 255, np.uint8), row[1]])
        tiles.append(pair)
    if not tiles:
        return
    H = tiles[0].shape[0]
    gap = np.full((H, 12, 3), 255, np.uint8)
    canvas = tiles[0]
    for t in tiles[1:]:
        canvas = np.hstack([canvas, gap, t])
    # 라벨
    x = 4
    for t in tiles:
        cv2.putText(canvas, "OFF", (x, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "ON", (x + t.shape[1] // 2 + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 150, 0), 1, cv2.LINE_AA)
        x += t.shape[1] + 12
    cv2.imencode(".png", canvas)[1].tofile(str(FIG / "fig2_pairs.png"))

def fig_results():
    d = json.loads((RES / "final_hybrid_eval.json").read_text(encoding="utf-8"))
    conds = ["clean", "jpeg", "blur", "dark"]
    labels = {"clean": "원본", "jpeg": "JPEG q35", "blur": "모션블러", "dark": "저조도(×0.6)"}
    keys = [("rule", "규칙", "#8ab4d8"), ("cnn", "학습 CNN", "#e08a5a"),
            ("hybrid_or", "결합(OR)", "#6aa86a")]
    x = np.arange(len(conds)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (k, name, color) in enumerate(keys):
        vals = [d["by_condition"][c][k]["balanced_acc"] for c in conds]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(0.5, ls="--", lw=1, color="#999")
    ax.set_xticks(x); ax.set_xticklabels([labels[c] for c in conds])
    ax.set_ylabel("balanced accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("실차 ON/OFF 대응쌍 test 94쌍(188장) — 차량 단위 누수 없는 분할", fontsize=10)
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig3_results.png", dpi=220); plt.close(fig)


def fig_control():
    d = json.loads((RES / "final_hybrid_eval.json").read_text(encoding="utf-8"))
    c = d["control_pairs"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    names = ["규칙", "학습 CNN"]
    on = [c["rule"]["on_acc"], c["cnn"]["on_acc"]]
    off = [c["rule"]["off_acc"], c["cnn"]["off_acc"]]
    x = np.arange(len(names)); w = 0.34
    b1 = ax.bar(x - w / 2, on, w, label="ON 정확도", color="#6aa86a")
    b2 = ax.bar(x + w / 2, off, w, label="OFF 정확도", color="#c0504d")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                    f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.15)
    ax.set_title("램프만 바꾼 통제쌍 20쌍(40장)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig4_control.png", dpi=220); plt.close(fig)


def fig_its():
    d = json.loads((RES / "final_its_eval.json").read_text(encoding="utf-8"))
    agg = d["agg"]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    modes = [("rule", "규칙만"), ("rescue", "결합(rescue)"), ("or", "결합(OR)")]
    vals = []
    for k, nm in modes:
        a = agg.get(k)
        if a:
            vals.append((nm, a["on"], a["off"], a["unk"]))
    x = np.arange(len(vals))
    on = [v[1] for v in vals]; off = [v[2] for v in vals]; unk = [v[3] for v in vals]
    ax.bar(x, on, 0.5, label="ON", color="#6aa86a")
    ax.bar(x, off, 0.5, bottom=on, label="OFF(무등화)", color="#c0504d")
    ax.bar(x, unk, 0.5, bottom=np.array(on) + np.array(off), label="UNKNOWN", color="#c9b458")
    for i, v in enumerate(vals):
        ax.text(i, v[1] + v[2] + v[3] + 2, f"{v[1]+v[2]+v[3]}대", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([v[0] for v in vals])
    ax.set_ylabel("검출 차량 수"); ax.legend(fontsize=8)
    ax.set_title("실제 ITS 야간 5세트 180프레임 — 판정 분포(정답 라벨 없음)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig5_its.png", dpi=220); plt.close(fig)


def fig_its_example():
    cands = sorted(glob.glob(r"D:\Cache\stealth_w4\final_eval\rescue_*\annotated\*.jpg"))
    if not cands:
        return
    pick = None
    for f in cands:
        if "서초" in f or "성남" in f:
            pick = f
            break
    pick = pick or cands[0]
    img = L.read_image(pick)
    if img is None:
        return
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(FIG / "fig6_its_example.jpg"))


def fig_video_frames():
    src = Path(r"D:\Cache\stealth_w4\video_demo\annotated.mp4")
    if not src.exists():
        return
    cap = cv2.VideoCapture(str(src))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = [int(n * 0.25), int(n * 0.55), int(n * 0.8)]
    out = []
    for i, p in enumerate(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, p)
        ok, fr = cap.read()
        if not ok:
            continue
        h = 250
        fr = cv2.resize(fr, (int(fr.shape[1] * h / fr.shape[0]), h))
        out.append(fr)
    cap.release()
    if out:
        h = out[0].shape[0]
        gap = np.full((h, 10, 3), 255, np.uint8)
        canvas = out[0]
        for o in out[1:]:
            canvas = np.hstack([canvas, gap, o])
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(FIG / "fig7_video.jpg"))


if __name__ == "__main__":
    fig_pipeline(); fig_pairs(); fig_results(); fig_control(); fig_its()
    fig_its_example(); fig_video_frames()
    print("figs:", sorted(p.name for p in FIG.glob("*")))
