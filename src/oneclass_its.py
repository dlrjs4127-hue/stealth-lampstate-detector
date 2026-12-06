"""원클래스 점수를 실제 ITS 라벨 81건에 적용 (E46)

켜진 차(ON)만으로 적합한 CLIP 가우시안을, 사람이 라벨링한 실제 ITS 81건에 적용한다.
- 목표: 실제 ITS에서 이상점수(소등 가능성)가 의미 있게 작동하는가
- 지표: ON 47건의 점수 분포(오경보율), OFF 2건의 순위, 크기 구간별 분포
출력: results/oneclass_its.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from final_pair_eval_io import load_pairs
from info_boost2 import clip_features
from oneclass_stealth import gauss_scores, auroc, dump
from eval_its_labelset import HUMAN

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
AUD = ROOT / "runs_audit" / "20261206_2221"


def main():
    # 1) 적합: train ON + 통제쌍 ON (실제 점등 크롭)
    tr_on = []
    for it in load_pairs():
        if it["split"] != "train":
            continue
        img = L.read_image(it["on"])
        if img is not None:
            tr_on.append(img)
    F_fit = clip_features(dump(tr_on, "fit_on"))

    # 2) 실제 ITS 81건 크롭(마스킹 없는 eval_crops)
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    imgs, meta = [], []
    for r in rows:
        i = int(r["idx"])
        if i not in HUMAN:
            continue
        img = L.read_image(AUD / r["crop"])
        if img is None:
            continue
        imgs.append(img)
        meta.append({"idx": i, "w": int(r["width"]), "human": HUMAN[i]})
    F = clip_features(dump(imgs, "its"))
    score = gauss_scores(F_fit, F)

    on_scores = [s for s, m in zip(score, meta) if m["human"] == "ON"]
    off_scores = [s for s, m in zip(score, meta) if m["human"] == "OFF"]
    unk_scores = [s for s, m in zip(score, meta) if m["human"] == "UNK"]

    out = {
        "fit_n": len(tr_on), "eval_n": len(meta),
        "on_n": len(on_scores), "off_n": len(off_scores), "unk_n": len(unk_scores),
        "auc_on_vs_off": round(auroc(on_scores, off_scores), 4) if off_scores else None,
        "on_score_median": round(float(np.median(on_scores)), 2) if on_scores else None,
        "off_scores": [round(float(s), 2) for s in off_scores],
        "off_rank_pct": [round(float((score > s).mean() * 100), 1) for s in off_scores],
        "threshold_p95_on": round(float(np.quantile(on_scores, 0.95)), 2) if on_scores else None,
        "by_bucket": {},
    }
    thr = out["threshold_p95_on"]
    for b, lo in (("big", 60), ("mid", 45), ("small", 0)):
        hi = 999 if b == "big" else (60 if b == "mid" else 45)
        sel = [(s, m) for s, m in zip(score, meta) if lo <= m["w"] < hi]
        if not sel:
            continue
        flag = [s > thr for s, m in sel if m["human"] == "ON"]
        out["by_bucket"][b] = {"n": len(sel), "on_count": len(flag),
                               "on_false_alarm_rate": round(float(np.mean(flag)), 3) if flag else None}
    (ROOT / "results" / "oneclass_its.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
