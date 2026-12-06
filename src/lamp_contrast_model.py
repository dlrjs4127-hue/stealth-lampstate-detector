"""모델 v2 — LampContrastNet (차체 대비 등화 대비 기반, 밝기 불변)

왜 다른 방향인가
  v1(소형 CNN)은 일반 대응쌍 0.920이지만 램프만 바꾼 통제쌍에서 0.600으로 무너졌다.
  원인은 '장면 밝기 = 점등' 지름길. v2는 그 지름길을 구조적으로 차단한다.
  판정 근거를 "등화 후보 패치의 밝기·색이 주변 차체보다 얼마나 강한가(대비)"로만 계산하고,
  절대 밝기는 특징에서 제거한다(차체 밝기로 나눈 비율 사용).

특징(전부 차체 대비 비율, 절대 밝기 없음)
  red_contrast   : 붉은 후보 패치의 (R−max(G,B)) / 차체 휘도
  white_contrast : 흰 후보 패치의 (V−차체 V) / 차체 V
  lamp_share     : 등화 후보 총 면적 / 크롭 면적
  lamp_count     : 후보 연결요소 수
  lower_bias     : 후보 중심이 하단에 몰려 있는가(후미등 prior)
  compact        : 최대 후보의 채움률(점광일수록 1에 가깝다)
  red_white_ratio: 붉은 증거 대비 흰 증거 비율(후면/정면 구분 신호)

모델: 로지스틱 회귀(설명 가능, 가중치 출력) → p_on
판정: p_on ≥ 0.60 ON / ≤ 0.35 OFF / 그 사이 UNKNOWN (선택적 판정)

출력: results/final_lamp_contrast.json, models/lamp_contrast_model.json
"""
import json
from pathlib import Path

import cv2
import numpy as np

import lamp_features as L
from final_pair_eval_io import load_pairs, BAL_DIR, RES

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
MODELS = ROOT / "models"
FEATS = ("red_contrast", "white_contrast", "lamp_share", "lamp_count",
         "lower_bias", "compact", "red_white_ratio", "max_area_ratio")


def _body_luma(crop):
    """차체 휘도 추정: 중앙 하단 영역의 중앙값(램프·배경 영향 최소화)."""
    h, w = crop.shape[:2]
    roi = crop[int(h * 0.45):int(h * 0.95), int(w * 0.20):int(w * 0.80)]
    if roi.size == 0:
        roi = crop
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(np.median(g)) + 1.0


def contrast_features(crop):
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if h < 10 or w < 10:
        return None
    body = _body_luma(crop)
    b, g, r = [crop[:, :, i].astype(np.float32) for i in range(3)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32); s = hsv[:, :, 1].astype(np.float32)

    red_mask = ((r - np.maximum(g, b)) > 20) & (r > 70)
    white_mask = (v > 200) & (s < 70)

    def stats(mask, value_map):
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8) * 255, 8)
        best_val = 0.0
        best_area = 0
        best_compact = 0.0
        lower_num = 0.0
        total_area = 0
        cnt = 0
        for k in range(1, n):
            area = int(st[k, cv2.CC_STAT_AREA])
            if area < 3:
                continue
            cnt += 1
            total_area += area
            comp = (lab == k)
            vals = value_map[comp]
            if vals.size == 0:
                continue
            mval = float(np.percentile(vals, 90))
            bw = max(1, int(st[k, cv2.CC_STAT_WIDTH])); bh = max(1, int(st[k, cv2.CC_STAT_HEIGHT]))
            compact = area / float(bw * bh)
            cy = st[k, cv2.CC_STAT_TOP] + bh / 2.0
            if mval > best_val:
                best_val, best_area, best_compact = mval, area, compact
            if cy > h * 0.5:
                lower_num += area
        return best_val, best_area, best_compact, total_area, cnt, lower_num

    r_val, r_area, r_comp, r_tot, r_cnt, r_low = stats(red_mask, (r - np.maximum(g, b)))
    w_val, w_area, w_comp, w_tot, w_cnt, w_low = stats(white_mask, v - body)

    area_crop = float(h * w)
    red_contrast = (r_val / body) if r_val > 0 else 0.0
    white_contrast = (max(0.0, w_val) / body) if w_val > 0 else 0.0
    lamp_share = (r_tot + w_tot) / area_crop
    lamp_count = float(r_cnt + w_cnt)
    lower_bias = (r_low + w_low) / max(1.0, r_tot + w_tot)
    compact = max(r_comp, w_comp)
    red_white_ratio = red_contrast / (white_contrast + 1e-6)
    max_area_ratio = max(r_area, w_area) / area_crop

    return {
        "red_contrast": red_contrast,
        "white_contrast": white_contrast,
        "lamp_share": lamp_share,
        "lamp_count": lamp_count,
        "lower_bias": lower_bias,
        "compact": compact,
        "red_white_ratio": min(red_white_ratio, 50.0),
        "max_area_ratio": max_area_ratio,
    }


def to_vec(f):
    return np.array([f[k] for k in FEATS], dtype=np.float64)


# ------------------------------------------------------------------ 로지스틱 회귀
def fit_logistic(X, y, l2=1e-2, iters=3000, lr=0.3):
    mu = X.mean(0); sd = X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        grad = Z.T @ (p - y) / len(y) + l2 * w
        w -= lr * grad
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "feats": list(FEATS)}


def predict(model, X):
    Z = (X - np.array(model["mu"])) / np.array(model["sd"])
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    return 1 / (1 + np.exp(-Z @ np.array(model["w"])))


def load_split(split):
    X, y, keys = [], [], []
    for it in load_pairs():
        if it["split"] != split:
            continue
        for col, lab in (("on", 1), ("off", 0)):
            img = L.read_image(it[col])
            f = contrast_features(img)
            if f is None:
                continue
            X.append(to_vec(f)); y.append(lab); keys.append(it["key"])
    return np.array(X), np.array(y, dtype=float), keys


def metrics(p, t, lo=0.35, hi=0.60):
    pred = (p >= 0.5).astype(int)
    on = t == 1; off = t == 0
    a = float((pred[on] == 1).mean()) if on.any() else 0.0
    b = float((pred[off] == 0).mean()) if off.any() else 0.0
    unk = float(((p > lo) & (p < hi)).mean())
    return {"n": int(len(t)), "on_acc": round(a, 4), "off_acc": round(b, 4),
            "balanced_acc": round((a + b) / 2, 4), "unknown_rate": round(unk, 4)}


def control_eval(model):
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    X, y = [], []
    for it in man["items"]:
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            crop = L.crop_with_pad(img, (x1, y1, x2, y2))
            f = contrast_features(crop)
            if f is None:
                continue
            X.append(to_vec(f)); y.append(truth)
    return metrics(predict(model, np.array(X)), np.array(y, dtype=float))


def main():
    Xtr, ytr, _ = load_split("train")
    Xva, yva, _ = load_split("val")
    Xte, yte, _ = load_split("test")
    model = fit_logistic(Xtr, ytr)
    out = {
        "features": list(FEATS),
        "weights": dict(zip(list(FEATS) + ["bias"], [round(w, 4) for w in model["w"]])),
        "train": metrics(predict(model, Xtr), ytr),
        "val": metrics(predict(model, Xva), yva),
        "test": metrics(predict(model, Xte), yte),
        "control": control_eval(model),
    }
    (MODELS / "lamp_contrast_model.json").write_text(json.dumps(model, ensure_ascii=False),
                                                     encoding="utf-8")
    (RES / "final_lamp_contrast.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
