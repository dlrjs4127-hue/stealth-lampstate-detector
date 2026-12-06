"""원클래스(켜진 차만으로 학습) 스텔스 탐지 검증 (E45)

질문: 스텔스(소등) 레퍼런스가 없어도, '켜진 차'만으로 소등 차를 골라낼 수 있는가?

설계(누수 없음)
  - 학습: train 분할의 **ON 이미지만** 사용 (정상=점등 분포 모델링)
  - 평가: test 분할의 ON(정상) vs OFF(이상) → AUROC, TPR@5%FPR
  - 추가: 램프 통제쌍(동일 장면 ON/OFF), 실제 ITS 라벨 81건

방법
  A. 대비 특징(8차원) 가우시안/Mahalanobis
  B. CLIP 특징(512차원) 가우시안
  C. CLIP 특징 kNN 거리(k=5)
  D. 규칙 기반(램프 증거 임계) 기준선
출력: results/oneclass_stealth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from final_pair_eval_io import load_pairs
from lamp_contrast_model import contrast_features, to_vec
from info_boost2 import clip_features

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
TMP = Path(r"D:\Cache\stealth_w4\oneclass_cache")
TMP.mkdir(parents=True, exist_ok=True)


def dump(imgs, prefix):
    import cv2
    paths = []
    for i, img in enumerate(imgs):
        fp = TMP / f"{prefix}{i:04d}.png"
        if not fp.exists():
            cv2.imencode(".png", img)[1].tofile(str(fp))
        paths.append(fp)
    return paths


def auroc(scores_neg, scores_pos):
    """score가 높을수록 '이상'. pos=이상(OFF)."""
    y = np.r_[np.zeros(len(scores_neg)), np.ones(len(scores_pos))]
    s = np.r_[scores_neg, scores_pos]
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tpr_at_fpr(scores_neg, scores_pos, fpr=0.05):
    thr = np.quantile(scores_neg, 1 - fpr) if len(scores_neg) else 0
    return float((np.array(scores_pos) > thr).mean()) if len(scores_pos) else 0.0


def gauss_scores(X_fit, X_eval, shrink=1e-3):
    mu = X_fit.mean(0)
    Xc = X_fit - mu
    cov = np.cov(Xc, rowvar=False) + shrink * np.eye(X_fit.shape[1])
    inv = np.linalg.pinv(cov)
    d = X_eval - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def knn_scores(X_fit, X_eval, k=5):
    from numpy.linalg import norm
    out = []
    for x in X_eval:
        d = norm(X_fit - x, axis=1)
        out.append(float(np.sort(d)[:k].mean()))
    return np.array(out)


def main():
    items = load_pairs()

    def split_imgs(split):
        on, off = [], []
        for it in items:
            if it["split"] != split:
                continue
            a = L.read_image(it["on"]); b = L.read_image(it["off"])
            if a is not None: on.append(a)
            if b is not None: off.append(b)
        return on, off

    tr_on, _ = split_imgs("train")
    te_on, te_off = split_imgs("test")

    # 대비 특징
    def cf(imgs):
        return np.array([to_vec(contrast_features(i)) for i in imgs])

    C_tr, C_on, C_off = cf(tr_on), cf(te_on), cf(te_off)

    # CLIP 특징
    F_tr = clip_features(dump(tr_on, "tr"))
    F_on = clip_features(dump(te_on, "on"))
    F_off = clip_features(dump(te_off, "off"))

    out = {"fit_on": len(tr_on), "test_on": len(te_on), "test_off": len(te_off), "methods": {}}

    # A. 대비 가우시안
    s_on = gauss_scores(C_tr, C_on); s_off = gauss_scores(C_tr, C_off)
    out["methods"]["A_contrast_gauss"] = {"auroc": round(auroc(s_on, s_off), 4),
                                          "tpr_at_5fpr": round(tpr_at_fpr(s_on, s_off), 4)}
    # B. CLIP 가우시안
    g_on = gauss_scores(F_tr, F_on); g_off = gauss_scores(F_tr, F_off)
    out["methods"]["B_clip_gauss"] = {"auroc": round(auroc(g_on, g_off), 4),
                                      "tpr_at_5fpr": round(tpr_at_fpr(g_on, g_off), 4)}
    # C. CLIP kNN
    k_on = knn_scores(F_tr, F_on); k_off = knn_scores(F_tr, F_off)
    out["methods"]["C_clip_knn"] = {"auroc": round(auroc(k_on, k_off), 4),
                                    "tpr_at_5fpr": round(tpr_at_fpr(k_on, k_off), 4)}
    # D. 규칙 기준선(램프 증거가 약할수록 이상)
    def rule_score(imgs):
        s = []
        for i in imgs:
            f = L.lamp_features(i)
            if f is None:
                s.append(1.0); continue
            ev = max(f["lower_red_ratio"] / 0.006, f["white_hot_ratio"] / 0.02,
                     f["red_blob_max"] / 6.0)
            s.append(-min(ev, 3.0))
        return np.array(s)
    r_on = rule_score(te_on); r_off = rule_score(te_off)
    out["methods"]["D_rule_baseline"] = {"auroc": round(auroc(r_on, r_off), 4),
                                         "tpr_at_5fpr": round(tpr_at_fpr(r_on, r_off), 4)}

    # 통제쌍(동일 장면 램프만 변경): 20쌍 ON만으로 적합 → OFF 검출
    from final_pair_eval_io import BAL_DIR
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    ctx_on, ctx_off = [], []
    for it in man["items"]:
        for suf, bucket in (("on", ctx_on), ("off", ctx_off)):
            img = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            bucket.append(L.crop_with_pad(img, (x1, y1, x2, y2)))
    Cc_on, Cc_off = cf(ctx_on), cf(ctx_off)
    Fc_on = clip_features(dump(ctx_on, "ct_on"))
    Fc_off = clip_features(dump(ctx_off, "ct_off"))
    out["control"] = {
        "n_pairs": len(man["items"]),
        "contrast_gauss": {"auroc": round(auroc(gauss_scores(Cc_on, Cc_on), gauss_scores(Cc_on, Cc_off)), 4)},
        "clip_knn": {"auroc": round(auroc(knn_scores(Fc_on, Fc_on, 1), knn_scores(Fc_on, Fc_off, 1)), 4)},
    }
    RES.joinpath("oneclass_stealth.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
