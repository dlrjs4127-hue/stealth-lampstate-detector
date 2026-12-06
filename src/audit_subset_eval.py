"""E18 감사 통과 부분집합 재평가

label_audit.py 의 플래그로 오염 의심 쌍을 제외한 뒤 규칙/CNN 성능을 다시 계산한다.
보고서에는 '전체'와 '감사 통과' 두 값을 함께 적는다.
"""
import json

import numpy as np

import lamp_features as L
from final_pair_eval_io import load_pairs, RES
from final_hybrid_eval import rule_state

EXCLUDE = {"label_swap_cnn", "label_swap_rule", "no_vehicle_both", "no_signal_cnn",
           "scene_changed_brightness"}


def agg(pred, truth):
    p = np.array(pred); t = np.array(truth)
    on, off = t == 1, t == 0
    a_on = float((p[on] == 1).mean()) if on.any() else 0.0
    a_off = float((p[off] == 0).mean()) if off.any() else 0.0
    return {"n": int(len(t)), "on_acc": round(a_on, 4), "off_acc": round(a_off, 4),
            "balanced_acc": round((a_on + a_off) / 2, 4)}


def main():
    audit = {json.loads(l)["key"]: json.loads(l)["flags"]
             for l in (RES / "audit_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    items = [i for i in load_pairs() if i["split"] == "test"]
    clean = [i for i in items if not (set(audit.get(i["key"], [])) & EXCLUDE)]

    import torch
    from final_train_lamp_cnn import LampCNN, to_tensor, MODELS
    net = LampCNN()
    net.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt", map_location="cpu"))
    net.eval()

    out = {"test_all": len(items), "test_audit_clean": len(clean)}
    for name, subset in (("all", items), ("audit_clean", clean)):
        rule_p, cnn_p, or_p, t = [], [], [], []
        with torch.no_grad():
            for it in subset:
                for col, truth in (("on", 1), ("off", 0)):
                    img = L.read_image(it[col])
                    st, _ = rule_state(L.lamp_features(img))
                    p = float(torch.sigmoid(net(to_tensor(img)[None])).item())
                    r = 1 if st == "on" else 0
                    c = 1 if p >= 0.5 else 0
                    rule_p.append(r); cnn_p.append(c); or_p.append(1 if (r or c) else 0); t.append(truth)
        out[name] = {"rule": agg(rule_p, t), "cnn": agg(cnn_p, t), "or": agg(or_p, t)}
    (RES / "final_audit_subset_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
