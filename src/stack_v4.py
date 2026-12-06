"""스택 v4 — 밝기 정규화 CNN + 대비 채널 (Ablation 결과 기반)

Ablation 관찰
  - CNN(RGB): 일반 0.920, 저조도(×0.4) 0.596, 통제쌍 0.600
  - CNN(밝기정규화): 일반 0.862, 저조도 0.856, 통제쌍 0.575
  - 대비: 일반 0.771, 저조도 0.537, 통제쌍 0.750
→ 서로 약점이 다르다. 밝기정규화 CNN + 대비를 스택하면 세 조건을 동시에 개선할 수 있는지 확인한다.

출력: results/final_stack_v4.json, models/lamp_stack_v4.json
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import lamp_features as L
from final_pair_eval_io import load_pairs, BAL_DIR, RES
from final_train_lamp_cnn import LampCNN, to_tensor
from lamp_contrast_model import contrast_features, to_vec, predict as contrast_predict

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
MODELS = ROOT / "models"


def bright_norm(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = float(g.mean()) + 1e-6
    return np.clip(img.astype(np.float32) * (100.0 / m), 0, 255).astype(np.uint8)


def main():
    net = LampCNN()
    net.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt", map_location="cpu"))
    net.eval()
    cm = json.loads((MODELS / "lamp_contrast_model.json").read_text(encoding="utf-8"))

    def probs(img):
        with torch.no_grad():
            a = float(torch.sigmoid(net(to_tensor(img)[None])).item())
            b = float(torch.sigmoid(net(to_tensor(bright_norm(img))[None])).item())
        f = contrast_features(img)
        c = float(contrast_predict(cm, to_vec(f)[None])[0]) if f is not None else 0.5
        return a, b, c

    def lg(p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def fit(X, y):
        mu = X.mean(0); sd = X.std(0) + 1e-9
        Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
        w = np.zeros(Z.shape[1])
        for _ in range(4000):
            p = 1 / (1 + np.exp(-Z @ w))
            w -= 0.3 * (Z.T @ (p - y) / len(y) + 1e-3 * w)
        return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}

    def apply(m, X):
        Z = np.hstack([(X - np.array(m["mu"])) / np.array(m["sd"]), np.ones((len(X), 1))])
        return 1 / (1 + np.exp(-Z @ np.array(m["w"])))

    def bal(p, t):
        p = np.asarray(p); t = np.asarray(t)
        pred = (p >= 0.5).astype(int)
        on, off = t == 1, t == 0
        a = float((pred[on] == 1).mean()) if on.any() else 0.0
        b = float((pred[off] == 0).mean()) if off.any() else 0.0
        return {"on_acc": round(a, 4), "off_acc": round(b, 4), "balanced_acc": round((a + b) / 2, 4)}

    # train으로 v4 스택 학습
    Xtr, ytr = [], []
    for it in load_pairs():
        if it["split"] != "train":
            continue
        for col, lab in (("on", 1), ("off", 0)):
            a, b, c = probs(L.read_image(it[col]))
            Xtr.append([lg(a), lg(b), lg(c)]); ytr.append(lab)
    Xtr = np.array(Xtr); ytr = np.array(ytr, dtype=float)
    m = fit(Xtr, ytr)
    (MODELS / "lamp_stack_v4.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")

    out = {"weights": m["w"], "conditions": {}}
    for sp, scale in (("test", 1.0), ("test_dark", 0.4), ("test_bright", 1.2)):
        X, y = [], []
        for it in load_pairs():
            if it["split"] != "test":
                continue
            for col, lab in (("on", 1), ("off", 0)):
                img = L.read_image(it[col])
                if scale != 1.0:
                    img = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
                a, b, c = probs(img)
                X.append([lg(a), lg(b), lg(c)]); y.append(lab)
        X = np.array(X); y = np.array(y, dtype=float)
        out["conditions"][sp] = {"stack_v4": bal(apply(m, X), y),
                                 "cnn": bal(1 / (1 + np.exp(-X[:, 0])), y),
                                 "cnn_bn": bal(1 / (1 + np.exp(-X[:, 1])), y),
                                 "contrast": bal(1 / (1 + np.exp(-X[:, 2])), y)}

    # 통제쌍
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    X, y = [], []
    for it in man["items"]:
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            crop = L.crop_with_pad(img, (x1, y1, x2, y2))
            a, b, c = probs(crop)
            X.append([lg(a), lg(b), lg(c)]); y.append(truth)
    X = np.array(X); y = np.array(y, dtype=float)
    out["control"] = {"stack_v4": bal(apply(m, X), y),
                      "cnn": bal(1 / (1 + np.exp(-X[:, 0])), y),
                      "cnn_bn": bal(1 / (1 + np.exp(-X[:, 1])), y),
                      "contrast": bal(1 / (1 + np.exp(-X[:, 2])), y)}
    (RES / "final_stack_v4.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
