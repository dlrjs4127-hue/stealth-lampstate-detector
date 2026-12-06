"""합성 소등쌍을 추가한 CLIP 프로브 학습 (E33)

비교
  A. 실제 대응쌍만 학습 (기준: test 0.9947 / 통제쌍 0.500)
  B. 실제 + 합성 소등쌍 학습 (합성 1:1 추가)
평가: test(실제 188장) / 램프 통제쌍(40장) / 저조도(×0.4)
특징은 한 번만 뽑아 캐시한다(clip_feats.npz).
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

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
TMP = Path(r"D:\Cache\stealth_w4\clip_cache")
TMP.mkdir(parents=True, exist_ok=True)
SYNTH = Path(r"D:\Cache\stealth_w4\synth_off")


def dump(imgs, prefix):
    paths = []
    for i, img in enumerate(imgs):
        fp = TMP / f"{prefix}{i:04d}.png"
        if not fp.exists():
            cv2.imencode(".png", img)[1].tofile(str(fp))
        paths.append(fp)
    return paths


def main():
    items = load_pairs()
    out = {}

    def gather(split, scale=1.0):
        imgs, ys, keys = [], [], []
        for it in items:
            if it["split"] != split:
                continue
            for col, lab in (("on", 1), ("off", 0)):
                img = L.read_image(it[col])
                if img is None:
                    continue
                if scale != 1.0:
                    img = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
                imgs.append(img); ys.append(lab); keys.append(it["key"])
        return imgs, ys, keys

    # ---------- 특징 추출(캐시)
    tr_imgs, tr_y, _ = gather("train")
    F_tr = clip_features(dump(tr_imgs, "tr"))
    te_imgs, te_y, _ = gather("test")
    F_te = clip_features(dump(te_imgs, "te"))
    dk_imgs, _, _ = gather("test", 0.4)
    F_dk = clip_features(dump(dk_imgs, "dk"))

    man = json.loads((Path(r"D:\Cache\stealth_w4\pairs108") / "pairs_manifest.json").read_text(encoding="utf-8"))
    ctrl_imgs, ctrl_y = [], []
    for it in man["items"]:
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(Path(r"D:\Cache\stealth_w4\pairs108\pairs") / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            ctrl_imgs.append(L.crop_with_pad(img, (x1, y1, x2, y2))); ctrl_y.append(truth)
    F_ct = clip_features(dump(ctrl_imgs, "ct"))

    # ---------- 합성 소등 특징
    synth_paths = sorted(SYNTH.glob("*_synthoff.jpg"))
    synth_imgs = []
    for p in synth_paths:
        img = L.read_image(p)
        if img is not None:
            synth_imgs.append(img)
    F_sy = clip_features(dump(synth_imgs, "sy")) if synth_imgs else np.zeros((0, F_tr.shape[1]))

    # ---------- A. 실제만
    mA = fit_logistic(F_tr, np.array(tr_y, dtype=float))
    out["A_real_only"] = {
        "test": bal(apply_logistic(mA, F_te), te_y),
        "dark": bal(apply_logistic(mA, F_dk), te_y),
        "control": bal(apply_logistic(mA, F_ct), ctrl_y),
    }

    # ---------- B. 실제 + 합성 소등
    X = np.vstack([F_tr, F_sy])
    y = np.concatenate([np.array(tr_y, dtype=float), np.zeros(len(F_sy))])
    mB = fit_logistic(X, y)
    out["B_real_plus_synth"] = {
        "train_n": int(len(y)), "synth_n": int(len(F_sy)),
        "test": bal(apply_logistic(mB, F_te), te_y),
        "dark": bal(apply_logistic(mB, F_dk), te_y),
        "control": bal(apply_logistic(mB, F_ct), ctrl_y),
    }

    # ---------- C. 합성만(참고)
    if len(F_sy) > 10:
        F_tr_on = F_tr[np.array(tr_y) == 1]
        Xc = np.vstack([F_tr_on, F_sy])
        yc = np.concatenate([np.ones(len(F_tr_on)), np.zeros(len(F_sy))])
        mC = fit_logistic(Xc, yc)
        out["C_synth_only"] = {
            "test": bal(apply_logistic(mC, F_te), te_y),
            "dark": bal(apply_logistic(mC, F_dk), te_y),
            "control": bal(apply_logistic(mC, F_ct), ctrl_y),
        }

    RES.joinpath("final_synth_off.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    (ROOT / "models" / "clip_probe_synth.json").write_text(json.dumps(mB, ensure_ascii=False),
                                                           encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
