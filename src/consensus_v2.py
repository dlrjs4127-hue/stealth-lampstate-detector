"""합의 분석 v2: CLIP 포화 진단 + 4모델 합의 (E61)

발견: CLIP 선형 프로브는 대응쌍에서 0.995였지만, 실제 ITS에서는 거의 항상 p_on≈1을 출력한다.
      즉 '상수 ON 예측기'로 퇴화해 변별력이 없다(정확도 0.96은 다수 클래스 비율 0.96과 같다).
      그래서 합의는 규칙·CNN·대비·스택 4개 모델로 계산한다.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import lamp_features as L
from eval_its_labelset import HUMAN
from lamp_signature import lamp_signature
from state_models import ClipState, ContrastState, StackState
from stealth_lamp_watch import LampCNN

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUN = ROOT / "runs_audit" / "20261206_2221"
RES = ROOT / "results"


def main():
    cnn = LampCNN(ROOT / "models" / "lamp_cnn_96.onnx")
    con = ContrastState()
    st = StackState()
    clip = ClipState()

    rows = []
    with (RUN / "detections.csv").open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            img = L.read_image(RUN / r["crop"])
            if img is None:
                continue
            p_cnn = float(cnn.p_on(img))
            p_con = float(con.p_on(img))
            p_st = float(st.p_on(p_cnn, p_con))
            p_clip = float(clip.p_on(img)) if clip.ok else None
            sig = lamp_signature(img) or {}
            v4 = [1 if sig.get("has_lamp") else 0, int(p_cnn >= 0.5), int(p_con >= 0.5), int(p_st >= 0.5)]
            rows.append({"idx": int(r["idx"]), "camera": r.get("camera"), "width": r.get("width"),
                         "p_cnn": round(p_cnn, 3), "p_contrast": round(p_con, 3),
                         "p_stack": round(p_st, 3), "p_clip": (round(p_clip, 3) if p_clip is not None else None),
                         "votes4": sum(v4), "human": HUMAN.get(int(r["idx"]), "")})

    with (RES / "consensus_v2.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    dist = {}
    for r in rows:
        dist[r["votes4"]] = dist.get(r["votes4"], 0) + 1

    lab = [r for r in rows if r["human"] in ("ON", "OFF")]
    by_vote = {}
    for r in lab:
        b = by_vote.setdefault(r["votes4"], {"n": 0, "correct": 0})
        b["n"] += 1
        pred_on = r["votes4"] >= 3
        b["correct"] += int((pred_on and r["human"] == "ON") or ((not pred_on) and r["human"] == "OFF"))
    table = {str(k): {"n": v["n"], "accuracy": round(v["correct"] / v["n"], 3)} for k, v in sorted(by_vote.items())}

    # CLIP 포화 진단
    clip_vals = [r["p_clip"] for r in rows if r["p_clip"] is not None]
    clip_on_rate = sum(1 for v in clip_vals if v >= 0.5) / max(1, len(clip_vals))
    clip_lab = [r for r in lab if r["p_clip"] is not None]
    clip_acc = sum(1 for r in clip_lab if (r["p_clip"] >= 0.5) == (r["human"] == "ON")) / max(1, len(clip_lab))
    on_share = sum(1 for r in lab if r["human"] == "ON") / max(1, len(lab))

    # 4모델 확정 규칙: 3표 이상 ON
    conf = [r for r in lab if r["votes4"] >= 3]
    conf_acc = sum(1 for r in conf if r["human"] == "ON") / max(1, len(conf))
    abst = [r for r in lab if r["votes4"] < 3]
    abst_acc = sum(1 for r in abst if r["human"] == "OFF") / max(1, len(abst))

    out = {
        "detections": len(rows),
        "vote4_distribution": {str(k): v for k, v in sorted(dist.items())},
        "labeled": len(lab), "labeled_on_share": round(on_share, 3),
        "by_vote4": table,
        "rule_ge3_confirm": {"n": len(conf), "precision_on": round(conf_acc, 3)},
        "rule_lt3_hold": {"n": len(abst), "off_rate": round(abst_acc, 3)},
        "clip_saturation": {"mean_p_on": round(sum(clip_vals) / max(1, len(clip_vals)), 3),
                            "on_rate": round(clip_on_rate, 3),
                            "accuracy_on_labels": round(clip_acc, 3),
                            "majority_baseline": round(on_share, 3)},
    }
    (RES / "model_consensus_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
