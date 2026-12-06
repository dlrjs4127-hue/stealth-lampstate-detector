"""채널 Ablation·밝기 강건성·램프 반응성 실험

ChatGPT 토론에서 제안된 검증을 실제로 수행한다.

1) 채널 비교(동일 test/통제쌍)
   - cnn        : RGB CNN (기준)
   - cnn_bn     : 입력 밝기 정규화 RGB CNN (크롭 평균휘도로 나눔, 재학습 없음)
   - contrast   : 대비 채널 단독
   - stack      : CNN + 대비
2) 밝기 강건성: test 이미지에 ×0.4/0.6/0.8/1.0/1.2 배율 적용 후 balanced accuracy
3) 램프 반응성: 통제쌍에서 Δp = P(ON|ON이미지) − P(ON|OFF이미지)
   평균·중앙값, ON>OFF 비율, 두 장 모두 정답 비율

출력: results/final_ablation.json, report/figs/fig8_brightness.png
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
FIG = ROOT / "report" / "figs"
SCALES = (0.4, 0.6, 0.8, 1.0, 1.2)


def bal(p, t):
    p = np.asarray(p); t = np.asarray(t)
    pred = (p >= 0.5).astype(int)
    on, off = t == 1, t == 0
    a = float((pred[on] == 1).mean()) if on.any() else 0.0
    b = float((pred[off] == 0).mean()) if off.any() else 0.0
    return {"on_acc": round(a, 4), "off_acc": round(b, 4), "balanced_acc": round((a + b) / 2, 4),
            "n": int(len(t))}


def main():
    net = LampCNN()
    net.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt", map_location="cpu"))
    net.eval()
    cm = json.loads((MODELS / "lamp_contrast_model.json").read_text(encoding="utf-8"))
    sm = json.loads((MODELS / "lamp_stack_model.json").read_text(encoding="utf-8"))

    def cnn_p(img, bright_norm=False):
        if img is None:
            return 0.5
        if bright_norm:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            m = float(g.mean()) + 1e-6
            img = np.clip(img.astype(np.float32) * (100.0 / m), 0, 255).astype(np.uint8)
        with torch.no_grad():
            return float(torch.sigmoid(net(to_tensor(img)[None])).item())

    def contrast_p(img):
        f = contrast_features(img)
        if f is None:
            return 0.5
        return float(contrast_predict(cm, to_vec(f)[None])[0])

    def stack_p(a, b):
        def lg(p):
            p = min(max(p, 1e-4), 1 - 1e-4)
            return np.log(p / (1 - p))
        z = (np.array([lg(a), lg(b)]) - np.array(sm["mu"])) / np.array(sm["sd"])
        z = np.append(z, 1.0)
        return float(1 / (1 + np.exp(-(z @ np.array(sm["w"])))))

    def scale_img(img, s):
        return np.clip(img.astype(np.float32) * s, 0, 255).astype(np.uint8)

    # ---- 1·2) test 셋: 채널별 정확도 + 밝기 강건성
    test = [i for i in load_pairs() if i["split"] == "test"]
    out = {"brightness": {}, "channels": {}}
    for s in SCALES:
        ps = {"cnn": [], "cnn_bn": [], "contrast": [], "stack": []}
        ys = []
        for it in test:
            for col, lab in (("on", 1), ("off", 0)):
                img = scale_img(L.read_image(it[col]), s)
                a = cnn_p(img); b = cnn_p(img, True); c = contrast_p(img)
                ps["cnn"].append(a); ps["cnn_bn"].append(b); ps["contrast"].append(c)
                ps["stack"].append(stack_p(a, c))
                ys.append(lab)
        out["brightness"][str(s)] = {k: bal(v, ys) for k, v in ps.items()}

    # ---- 3) 통제쌍: 채널별 정확도 + 반응성
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for it in man["items"]:
        d = {"id": it["id"]}
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            crop = L.crop_with_pad(img, (x1, y1, x2, y2))
            a = cnn_p(crop); b = cnn_p(crop, True); c = contrast_p(crop)
            d[suf] = {"truth": truth, "cnn": a, "cnn_bn": b, "contrast": c,
                      "stack": stack_p(a, c)}
        if "on" in d and "off" in d:
            rows.append(d)

    chans = ("cnn", "cnn_bn", "contrast", "stack")
    ctrl = {}
    for ch in chans:
        ps, ys = [], []
        dp = []
        for r in rows:
            ps += [r["on"][ch], r["off"][ch]]; ys += [1, 0]
            dp.append(r["on"][ch] - r["off"][ch])
        dp = np.array(dp)
        ctrl[ch] = dict(bal(ps, ys),
                        dp_mean=round(float(dp.mean()), 4),
                        dp_median=round(float(np.median(dp)), 4),
                        on_gt_off=round(float((dp > 0).mean()), 4),
                        both_correct=round(float(np.mean(
                            [(r["on"][ch] >= 0.5) and (r["off"][ch] < 0.5) for r in rows])), 4))
    out["channels"]["control"] = ctrl
    out["channels"]["test"] = {k: v for k, v in out["brightness"]["1.0"].items()}
    out["n_control_pairs"] = len(rows)

    (RES / "final_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")

    # 그림: 밝기 강건성
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = "Malgun Gothic"
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        labels = {"cnn": "CNN(RGB)", "cnn_bn": "CNN(밝기정규화)", "contrast": "대비 채널",
                  "stack": "스택"}
        colors = {"cnn": "#c0504d", "cnn_bn": "#d8a13a", "contrast": "#3f6fa8", "stack": "#3f9f5f"}
        xs = [float(s) for s in SCALES]
        for ch in chans:
            ys = [out["brightness"][str(s)][ch]["balanced_acc"] for s in SCALES]
            ax.plot(xs, ys, marker="o", ms=4, label=labels[ch], color=colors[ch])
        ax.set_xlabel("밝기 배율", fontsize=9); ax.set_ylabel("balanced accuracy", fontsize=9)
        ax.set_ylim(0.3, 1.0); ax.grid(alpha=.25)
        ax.set_title("밝기 변화에 따른 판정 성능(test 94쌍)", fontsize=10)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout(); fig.savefig(FIG / "fig8_brightness.png", dpi=220); plt.close(fig)
    except Exception as e:
        print("fig skip", e)

    print(json.dumps({"test": out["channels"]["test"], "control": ctrl}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
