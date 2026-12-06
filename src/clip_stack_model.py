"""CLIP + 대비 채널 스택 (E31)

관찰
  CLIP ViT-B/32 선형 프로브: test 0.9947, 저조도 0.8723, 램프 통제쌍 0.500
  대비 채널: test 0.771, 저조도 0.537, 통제쌍 0.750
→ 두 채널을 결합하면 세 조건을 동시에 만족하는지 확인한다.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from final_pair_eval_io import load_pairs
from info_boost2 import clip_features, fit_logistic, apply_logistic, bal
from lamp_contrast_model import contrast_features, to_vec, predict as contrast_predict

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
MODELS = ROOT / "models"
TMP = Path(r"D:\Cache\stealth_w4\clip_dark")


def contrast_probs(imgs, cm):
    vecs = []
    for img in imgs:
        f = contrast_features(img)
        vecs.append(to_vec(f) if f is not None else np.zeros(8))
    return contrast_predict(cm, np.array(vecs))


def main():
    cm = json.loads((MODELS / "lamp_contrast_model.json").read_text(encoding="utf-8"))
    items = load_pairs()
    TMP.mkdir(parents=True, exist_ok=True)

    def dump(imgs, prefix):
        paths = []
        for i, img in enumerate(imgs):
            fp = TMP / f"{prefix}{i:04d}.png"
            cv2.imencode(".png", img)[1].tofile(str(fp))
            paths.append(fp)
        return paths

    def gather(split, scale=1.0):
        imgs, ys = [], []
        for it in items:
            if it["split"] != split:
                continue
            for col, lab in (("on", 1), ("off", 0)):
                img = L.read_image(it[col])
                if img is None:
                    continue
                if scale != 1.0:
                    img = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
                imgs.append(img); ys.append(lab)
        return imgs, ys

    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))

    # 1) CLIP 선형 프로브를 train으로 학습 → train 확률(스택 계수용)
    tr_imgs, tr_y = gather("train")
    Xtr_feat = clip_features(dump(tr_imgs, "tr"))
    probe = fit_logistic(Xtr_feat, np.array(tr_y, dtype=float))
    p_clip_tr = apply_logistic(probe, Xtr_feat)
    p_con_tr = contrast_probs(tr_imgs, cm)

    # 2) 스택(CLIP 확률 + 대비 확률)
    Xtr = np.stack([lg(p_clip_tr), lg(p_con_tr)], 1)
    stack = fit_logistic(Xtr, np.array(tr_y, dtype=float))

    out = {"stack_weights": stack["w"], "conditions": {}}
    for tag, scale in (("test", 1.0), ("test_dark_0.4", 0.4)):
        imgs, ys = gather("test", scale)
        pc = apply_logistic(probe, clip_features(dump(imgs, f"{tag}_")))
        pv = contrast_probs(imgs, cm)
        X = np.stack([lg(pc), lg(pv)], 1)
        out["conditions"][tag] = {"clip": bal(pc, ys), "contrast": bal(pv, ys),
                                  "stack": bal(apply_logistic(stack, X), ys)}
        print(tag, {k: v["balanced_acc"] for k, v in out["conditions"][tag].items()}, flush=True)

    # 통제쌍
    man = json.loads((Path(r"D:\Cache\stealth_w4\pairs108") / "pairs_manifest.json").read_text(encoding="utf-8"))
    ctrl, cy = [], []
    for it in man["items"]:
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(Path(r"D:\Cache\stealth_w4\pairs108\pairs") / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            ctrl.append(L.crop_with_pad(img, (x1, y1, x2, y2))); cy.append(truth)
    cpc = apply_logistic(probe, clip_features(dump(ctrl, "ct_")))
    cpv = contrast_probs(ctrl, cm)
    Xc = np.stack([lg(cpc), lg(cpv)], 1)
    out["control"] = {"clip": bal(cpc, cy), "contrast": bal(cpv, cy),
                      "stack": bal(apply_logistic(stack, Xc), cy)}
    print("control", {k: v["balanced_acc"] for k, v in out["control"].items()}, flush=True)

    (ROOT / "results" / "final_clip_stack.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (MODELS / "clip_stack_model.json").write_text(
        json.dumps({"stack": stack, "probe": probe}, ensure_ascii=False), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
