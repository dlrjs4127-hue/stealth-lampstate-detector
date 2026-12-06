"""E14 최종 비교표: 규칙 vs 학습 CNN vs 결합 — 누수 없는 차량 단위 분할

규칙 : 2026-12-01 문서로 고정한 임계(사전 지정, test에서 재선택 없음)
CNN  : 96x96 소형 CNN(오늘 학습, train 분할만 사용)
조건 : clean / jpeg35 / blur / dark  + 램프만 바꾼 통제쌍(20쌍)
지표 : ON/OFF 정확도, balanced accuracy, UNKNOWN 비율(규칙 화질 게이트)

출력: results/final_hybrid_eval.json, results/final_hybrid_rows.jsonl
"""
import json

import numpy as np

import lamp_features as L
from final_pair_eval_io import load_pairs, BAL_DIR, RES

RULE = {"lower_red": 0.006, "red_blob": 6, "red_ratio": 0.004, "white": 0.02}
KINDS = ("clean", "jpeg", "blur", "dark")


def rule_state(f, gate=True):
    if f is None:
        return "unknown", "no_crop"
    if gate:
        q = L.quality_gate(f)
        if q:
            return "unknown", q
    if (f["lower_red_ratio"] >= RULE["lower_red"]
            or (f["red_blob_max"] >= RULE["red_blob"] and f["red_ratio"] >= RULE["red_ratio"])
            or f["white_hot_ratio"] >= RULE["white"]):
        return "on", "evidence"
    return "off", "no_evidence"


def agg(preds, truths, unk=None):
    """UNKNOWN 은 '오답'으로 처리한다.

    unk 가 주어지면 분모는 정답 라벨 전체로 두고, UNKNOWN 은 정답으로 세지 않는다.
    (2026-12-06 감사: 이전 구현은 UNKNOWN 을 OFF 로 세어 OFF 정확도를 과대평가했다.)
    """
    p = np.asarray(preds); t = np.asarray(truths)
    on, off = t == 1, t == 0
    if unk is not None:
        u = np.asarray(unk)
        on_acc = float(((p[on] == 1) & (~u[on])).mean()) if on.any() else 0.0
        off_acc = float(((p[off] == 0) & (~u[off])).mean()) if off.any() else 0.0
    else:
        on_acc = float((p[on] == 1).mean()) if on.any() else 0.0
        off_acc = float((p[off] == 0).mean()) if off.any() else 0.0
    d = {"n": int(len(t)), "on_acc": round(on_acc, 4), "off_acc": round(off_acc, 4),
         "balanced_acc": round((on_acc + off_acc) / 2, 4)}
    if unk is not None:
        d["unknown_rate"] = round(float(np.mean(u)), 4)
    return d


def main():
    import torch
    from final_train_lamp_cnn import LampCNN, to_tensor, MODELS
    net = LampCNN()
    net.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt", map_location="cpu"))
    net.eval()

    items = load_pairs()
    test = [i for i in items if i["split"] == "test"]
    train = [i for i in items if i["split"] == "train"]

    def run_pair_set(sel, kind):
        rows = []
        with torch.no_grad():
            for it in sel:
                for col, truth in (("on", 1), ("off", 0)):
                    img = L.degrade(L.read_image(it[col]), kind)
                    st, _ = rule_state(L.lamp_features(img))
                    p_on = float(torch.sigmoid(net(to_tensor(img)[None])).item())
                    rows.append({"key": it["key"], "kind": col, "truth": truth,
                                 "rule": st, "p_on": p_on})
        return rows

    out = {"rule_fixed_thresholds": RULE, "test_pairs": len(test), "by_condition": {}}
    dump_rows = []
    for kind in KINDS:
        rows = run_pair_set(test, kind)
        t = [r["truth"] for r in rows]
        r_on = [1 if r["rule"] == "on" else 0 for r in rows]
        unk = [r["rule"] == "unknown" for r in rows]
        c_on = [1 if r["p_on"] >= 0.5 else 0 for r in rows]
        both_on = [1 if (a == 1 and b == 1) else 0 for a, b in zip(r_on, c_on)]
        either = [1 if (a == 1 or b == 1) else 0 for a, b in zip(r_on, c_on)]
        rescue, runk = [], []
        for r in rows:
            if r["rule"] == "unknown":
                rescue.append(1 if r["p_on"] >= 0.5 else 0); runk.append(False)
            else:
                rescue.append(1 if r["rule"] == "on" else 0); runk.append(False)
        out["by_condition"][kind] = {
            "rule": agg(r_on, t, unk),
            "rule_decisive_only": agg([p for p, u in zip(r_on, unk) if not u],
                                      [x for x, u in zip(t, unk) if not u]),
            # CNN 은 UNKNOWN 을 내지 않는다(이진). 중간확률 비율은 참고값으로 따로 남긴다.
            "cnn": dict(agg(c_on, t), mid_band_rate=round(float(np.mean([0.30 < r["p_on"] < 0.70 for r in rows])), 4)),
            "hybrid_and": agg(both_on, t),
            "hybrid_or": agg(either, t),
            "hybrid_rescue": agg(rescue, t, runk),
            "agreement": round(float(np.mean([r_on[i] == c_on[i] for i in range(len(rows))])), 4),
        }
        if kind == "clean":
            dump_rows = rows

    # 램프만 바꾼 통제쌍(20쌍) — "CNN은 램프를 보는가"
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    ctrl = {"rule": [], "cnn": [], "truth": []}
    with torch.no_grad():
        for it in man["items"]:
            for suf, truth in (("on", 1), ("off", 0)):
                fp = BAL_DIR / "pairs" / f"{it['id']}_{suf}.png"
                if not fp.exists():
                    continue
                img = L.read_image(fp)
                x1, y1, x2, y2 = it["box"]
                crop = L.crop_with_pad(img, (x1, y1, x2, y2))
                st, _ = rule_state(L.lamp_features(crop))
                ctrl["rule"].append(1 if st == "on" else 0)
                ctrl["cnn"].append(1 if float(torch.sigmoid(net(to_tensor(crop)[None])).item()) >= 0.5 else 0)
                ctrl["truth"].append(truth)
    out["control_pairs"] = {"n_pairs": len(man["items"]),
                            "rule": agg(ctrl["rule"], ctrl["truth"]),
                            "cnn": agg(ctrl["cnn"], ctrl["truth"])}

    tr_rows = run_pair_set(train, "clean")
    out["train_reference"] = {
        "rule": agg([1 if r["rule"] == "on" else 0 for r in tr_rows], [r["truth"] for r in tr_rows],
                    [r["rule"] == "unknown" for r in tr_rows]),
        "cnn": agg([1 if r["p_on"] >= 0.5 else 0 for r in tr_rows], [r["truth"] for r in tr_rows]),
    }

    (RES / "final_hybrid_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    (RES / "final_hybrid_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dump_rows), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
