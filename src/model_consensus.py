"""모델 합의(컨센서스) 분석 (E59)

질문: 서로 다른 4개 모델(규칙·CNN·대비·CLIP)이 같은 판정을 내릴 때, 그 판정은 얼마나 믿을 수 있는가?
방법: 실제 ITS 1,045검출 전체에 4개 모델을 각각 적용하고, 사람 라벨 81건에서 합의 수준별 정확도를 측정.

의미: 단일 모델 점수 대신 '몇 개가 동의했는가'를 신뢰도로 쓰면, 판정을 보류할 지점을 데이터로 정할 수 있다.
출력: results/model_consensus.json, results/consensus_votes.csv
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


def labeled_eval():
    """labels.csv(사람 라벨 81건)에 5개 모델을 적용해 합의 수준별 정확도를 계산한다."""

    cnn = LampCNN(ROOT / "models" / "lamp_cnn_96.onnx")
    contrast = ContrastState()
    stack = StackState()
    clip = ClipState()
    lab_path = RUN / "labels.csv"
    rows = []
    with lab_path.open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            human = HUMAN.get(int(r["idx"]))
            if human not in ("ON", "OFF"):
                continue
            img = L.read_image(RUN / r["crop"])
            if img is None:
                continue
            p_cnn = float(cnn.p_on(img))
            p_con = float(contrast.p_on(img))
            p_st = float(stack.p_on(p_cnn, p_con))
            p_clip = float(clip.p_on(img)) if clip.ok else 0.5
            sig = lamp_signature(img) or {}
            votes = [1 if sig.get("has_lamp") else 0, int(p_cnn >= 0.5), int(p_con >= 0.5),
                     int(p_st >= 0.5)] + ([int(p_clip >= 0.5)] if clip.ok else [])
            rows.append({"idx": r["idx"], "human": human, "votes_on": sum(votes),
                         "votes_total": len(votes), "p_cnn": round(p_cnn, 3),
                         "p_contrast": round(p_con, 3), "p_stack": round(p_st, 3),
                         "p_clip": round(p_clip, 3)})
    by_vote = {}
    for r in rows:
        b = by_vote.setdefault(r["votes_on"], {"n": 0, "correct": 0})
        b["n"] += 1
        pred_on = r["votes_on"] * 2 > r["votes_total"]
        b["correct"] += int((pred_on and r["human"] == "ON") or ((not pred_on) and r["human"] == "OFF"))
    table = {str(k): {"n": v["n"], "accuracy": round(v["correct"] / v["n"], 3)}
             for k, v in sorted(by_vote.items())}
    allacc = round(sum(v["correct"] for v in by_vote.values()) / max(1, len(rows)), 3)
    return {"labeled": len(rows), "majority_accuracy": allacc,
            "by_vote": table,
            "on_assert_votes_min": min([int(k) for k, v in table.items()
                                        if v["accuracy"] >= 0.95] or [len(rows)]),
            "rows": rows}


def main():
    cnn = LampCNN(ROOT / "models" / "lamp_cnn_96.onnx")
    contrast = ContrastState()
    stack = StackState()
    clip = ClipState()
    print("clip", clip.ok, flush=True)

    labels = {}
    lab_path = RUN / "labels.csv"
    if lab_path.exists():
        with lab_path.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                lab = (r.get("human_label") or r.get("label") or "").strip().upper()
                if lab:
                    labels[str(r.get("idx") or r.get("index"))] = lab

    rows = []
    with (RUN / "detections.csv").open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            crop_rel = r.get("crop", "")
            img = L.read_image(RUN / crop_rel)
            if img is None:
                continue
            p_cnn = float(cnn.p_on(img)) if hasattr(cnn, "p_on") else 0.5
            p_con = float(contrast.p_on(img))
            p_stack = float(stack.p_on(p_cnn, p_con))
            p_clip = float(clip.p_on(img)) if clip.ok else 0.5
            _sig = lamp_signature(img) or {}
            rule_on = 1 if _sig.get('has_lamp') else 0
            votes = [rule_on, int(p_cnn >= 0.5), int(p_con >= 0.5), int(p_stack >= 0.5)]
            if clip.ok:
                votes.append(int(p_clip >= 0.5))
            rows.append({"idx": r.get("idx"), "camera": r.get("camera"),
                         "width": round(L.box_width(r.get("box", "[]")), 0) if hasattr(L, "box_width") else "",
                         "rule_on": rule_on, "p_cnn": round(p_cnn, 3), "p_contrast": round(p_con, 3),
                         "p_stack": round(p_stack, 3), "p_clip": round(p_clip, 3),
                         "votes_on": sum(votes), "votes_total": len(votes),
                         "human": labels.get(str(r.get("idx")), "")})

    with (RES / "consensus_votes.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n = len(rows)
    total_v = rows[0]["votes_total"]
    dist = {}
    for r in rows:
        dist[r["votes_on"]] = dist.get(r["votes_on"], 0) + 1

    # 사람 라벨이 있는 부분에서 합의별 정확도
    lab = [r for r in rows if r["human"] in ("ON", "OFF")]
    by_vote = {}
    for r in lab:
        b = by_vote.setdefault(r["votes_on"], {"n": 0, "on": 0, "off": 0})
        b["n"] += 1
        b["on" if r["human"] == "ON" else "off"] += 1
    acc = {}
    for k, b in by_vote.items():
        acc[k] = {"n": b["n"], "on": b["on"], "off": b["off"],
                  "agreement_with_majority": round((b["on"] if b["on"] >= b["off"] else b["off"]) / b["n"], 3)}

    out = {"detections": n, "models": ["rule", "cnn", "contrast", "stack"] + (["clip"] if clip.ok else []),
           "vote_distribution": {str(k): v for k, v in sorted(dist.items())},
           "labeled": len(lab), "by_vote": {str(k): v for k, v in sorted(by_vote.items())},
           "camera_note": "votes_on = 점등이라고 답한 모델 수",
           "labeled_eval": labeled_eval()}
    (RES / "model_consensus.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
