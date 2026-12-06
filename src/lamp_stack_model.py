"""모델 v3 — 스택(Hybrid-2): CNN 확률 + 대비 모델 확률 결합 + 불일치 보류

v1(CNN): 자연 대응쌍 0.920 / 통제쌍 0.600
v2(대비 모델): 자연 대응쌍 0.771 / 통제쌍 0.750
v3: 두 확률을 train에서 로지스틱으로 결합(스택). 추가로 '두 모델이 같은 방향으로 확신할 때만
    판정'하는 합의 게이트(agreement)를 평가한다.

출력: results/final_stack.json, models/lamp_stack_model.json
"""
import json
from pathlib import Path

import numpy as np
import torch

import lamp_features as L
from final_pair_eval_io import load_pairs, BAL_DIR, RES
from final_train_lamp_cnn import LampCNN, to_tensor
from lamp_contrast_model import contrast_features, to_vec as contrast_vec, predict as contrast_predict

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
MODELS = ROOT / "models"


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def metrics(p, t, lo=0.35, hi=0.60):
    p = np.asarray(p); t = np.asarray(t)
    pred = (p >= 0.5).astype(int)
    on, off = t == 1, t == 0
    a = float((pred[on] == 1).mean()) if on.any() else 0.0
    b = float((pred[off] == 0).mean()) if off.any() else 0.0
    return {"n": int(len(t)), "on_acc": round(a, 4), "off_acc": round(b, 4),
            "balanced_acc": round((a + b) / 2, 4),
            "unknown_rate": round(float(((p > lo) & (p < hi)).mean()), 4)}


def agreement_metrics(pc, pv, y, on_th=0.60, off_th=0.35):
    pred, unk = [], []
    for a, b in zip(pc, pv):
        sa = "on" if a >= on_th else ("off" if a <= off_th else "unk")
        sb = "on" if b >= on_th else ("off" if b <= off_th else "unk")
        if sa == sb and sa in ("on", "off"):
            pred.append(1 if sa == "on" else 0); unk.append(False)
        else:
            pred.append(0); unk.append(True)
    pred = np.array(pred); unk = np.array(unk); t = np.asarray(y)
    on, off = t == 1, t == 0
    a_ = float(((pred[on] == 1) & (~unk[on])).mean()) if on.any() else 0.0
    b_ = float(((pred[off] == 0) & (~unk[off])).mean()) if off.any() else 0.0
    return {"n": int(len(t)), "on_acc": round(a_, 4), "off_acc": round(b_, 4),
            "balanced_acc": round((a_ + b_) / 2, 4),
            "unknown_rate": round(float(unk.mean()), 4),
            "coverage": round(float((~unk).mean()), 4)}


class Probs:
    """CNN(크롭 입력)과 대비 모델(크롭 입력)의 확률을 계산하는 도우미."""

    def __init__(self, contrast_model):
        self.cm = contrast_model
        self.net = LampCNN()
        self.net.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt", map_location="cpu"))
        self.net.eval()

    def cnn(self, crops):
        out = []
        with torch.no_grad():
            for c in crops:
                if c is None or c.size == 0:
                    out.append(0.5); continue
                out.append(float(torch.sigmoid(self.net(to_tensor(c)[None])).item()))
        return np.array(out)

    def contrast(self, crops):
        vecs = []
        for c in crops:
            f = contrast_features(c) if c is not None and c.size else None
            vecs.append(contrast_vec(f) if f is not None else np.zeros(8))
        return contrast_predict(self.cm, np.array(vecs))


def fit_stack(pc, pv, y):
    X = np.stack([logit(pc), logit(pv)], 1)
    mu = X.mean(0); sd = X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(3)
    for _ in range(4000):
        p = 1 / (1 + np.exp(-Z @ w))
        w -= 0.3 * (Z.T @ (p - y) / len(y) + 1e-3 * w)
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def apply_stack(m, pc, pv):
    X = np.stack([logit(pc), logit(pv)], 1)
    Z = np.hstack([(X - np.array(m["mu"])) / np.array(m["sd"]), np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-Z @ np.array(m["w"])))


def main():
    cm = json.loads((MODELS / "lamp_contrast_model.json").read_text(encoding="utf-8"))
    P = Probs(cm)
    items = load_pairs()

    data = {}
    for sp in ("train", "val", "test"):
        crops, y = [], []
        for it in items:
            if it["split"] != sp:
                continue
            for col, lab in (("on", 1), ("off", 0)):
                crops.append(L.read_image(it[col])); y.append(lab)
        data[sp] = (P.cnn(crops), P.contrast(crops), np.array(y, dtype=float))

    m = fit_stack(*data["train"])
    (MODELS / "lamp_stack_model.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")

    out = {"stack_weights": m["w"], "splits": {}}
    for sp in ("train", "val", "test"):
        pc, pv, y = data[sp]
        out["splits"][sp] = {
            "cnn": metrics(pc, y), "contrast": metrics(pv, y),
            "stack": metrics(apply_stack(m, pc, pv), y),
            "agreement": agreement_metrics(pc, pv, y)}

    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    crops, cy = [], []
    for it in man["items"]:
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            crops.append(L.crop_with_pad(img, (x1, y1, x2, y2))); cy.append(truth)
    cpc, cpv = P.cnn(crops), P.contrast(crops)
    cy = np.array(cy, dtype=float)
    out["control"] = {"cnn": metrics(cpc, cy), "contrast": metrics(cpv, cy),
                      "stack": metrics(apply_stack(m, cpc, cpv), cy),
                      "agreement": agreement_metrics(cpc, cpv, cy)}

    # OFF 오판 12건 재검토
    labels = json.loads((RES / "off_labeling.json").read_text(encoding="utf-8"))
    idx = json.loads((RES / "off_sheet_index.json").read_text(encoding="utf-8"))
    frame_cache = {}
    review_crops, review_meta = [], []
    for rec in idx:
        run = rec["run"]
        if run not in frame_cache:
            summ = json.loads((Path(r"D:\Cache\stealth_w4") / run / "summary.json").read_text(encoding="utf-8"))
            frame_cache[run] = sorted([p for p in Path(summ["input"]).rglob("*")
                                       if p.suffix.lower() in (".png", ".jpg")])
        frames = frame_cache[run]
        fi = int(rec["frame"])
        if fi >= len(frames):
            continue
        img = L.read_image(frames[fi])
        if img is None:
            continue
        x1, y1, x2, y2 = rec["box"]
        pad = int(0.10 * max(x2 - x1, y2 - y1))
        H, W = img.shape[:2]
        crop = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
        if crop.size == 0:
            continue
        review_crops.append(crop)
        review_meta.append({"n": rec["n"], "human": labels["labels"][str(rec["n"])], "w": rec["w"]})

    rpc, rpv = P.cnn(review_crops), P.contrast(review_crops)
    rps = apply_stack(m, rpc, rpv)

    def st(p):
        return "on" if p >= 0.60 else ("off" if p <= 0.35 else "unknown")

    rows = []
    for i, meta in enumerate(review_meta):
        rows.append(dict(meta, cnn=round(float(rpc[i]), 3), contrast=round(float(rpv[i]), 3),
                         stack=round(float(rps[i]), 3),
                         state_cnn=st(rpc[i]), state_contrast=st(rpv[i]), state_stack=st(rps[i])))
    out["off_review"] = rows
    out["off_review_summary"] = {
        "n": len(rows),
        "human_true_off": sum(1 for r in rows if r["human"] == "true_off"),
        "cnn_off_claims": sum(1 for r in rows if r["state_cnn"] == "off"),
        "contrast_off_claims": sum(1 for r in rows if r["state_contrast"] == "off"),
        "stack_off_claims": sum(1 for r in rows if r["state_stack"] == "off"),
        "stack_unknown": sum(1 for r in rows if r["state_stack"] == "unknown"),
    }
    (RES / "final_stack.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
