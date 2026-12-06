"""E14 최종 평가: 실제 ON/OFF 대응쌍에서 규칙 기반 등화 판정 (차량 단위 누수 없는 분할)

- 데이터: 실차 ON/OFF 대응쌍 628쌍 (동일 차량·동일 장면, 등화만 다른 쌍)
- 분할: 파일 접두 해시 = 차량/장면 식별자 → 해시 기반 70/15/15 그룹 분할(누수 없음)
- 캘리브레이션: val에서 (on_th, off_th) 격자 선택, test에는 고정 적용
- 열화: clean / jpeg35 / blur / dark
- 지표: ON 정확도, OFF 정확도, balanced accuracy(UNKNOWN은 오답 처리), UNKNOWN 비율,
        decisive coverage 안에서의 정확도

출력: results/final_pair_eval.json, results/final_pair_features.npz
"""
import csv
import json
from pathlib import Path

import numpy as np

import lamp_features as L
from final_pair_eval_io import load_pairs, PAIR_DIR, BAL_DIR, RES

PARAM_KEYS = ("red_ratio_hi", "red_blob_hi", "lower_red_hi", "white_hi", "white_blob_hi")


def params_for(scale, on_th, off_th):
    p = dict(L.DEFAULT_PARAMS)
    for k in PARAM_KEYS:
        p[k] = L.DEFAULT_PARAMS[k] * scale
    p["on_th"], p["off_th"] = on_th, off_th
    return p


def eval_items(items, kind="clean", scale=1.0, on_th=0.9, off_th=0.35,
               view="rear", cache=None):
    p = params_for(scale, on_th, off_th)
    ok_on = ok_off = n_on = n_off = unk = dec = dec_ok = 0
    for it in items:
        for col, truth in (("on", "on"), ("off", "off")):
            f = cache[it["key"], col] if cache is not None else \
                L.lamp_features(L.degrade(L.read_image(it[col]), kind))
            st, sc, why = L.decide(f, view=view, p=p)
            if truth == "on":
                n_on += 1; ok_on += st == "on"
            else:
                n_off += 1; ok_off += st == "off"
            if st == "unknown":
                unk += 1
            else:
                dec += 1; dec_ok += (st == truth)
    acc_on = ok_on / max(1, n_on); acc_off = ok_off / max(1, n_off)
    return {"n_on": n_on, "n_off": n_off,
            "on_acc": round(acc_on, 4), "off_acc": round(acc_off, 4),
            "balanced_acc": round((acc_on + acc_off) / 2, 4),
            "unknown_rate": round(unk / max(1, n_on + n_off), 4),
            "coverage": round(dec / max(1, n_on + n_off), 4),
            "decisive_acc": round(dec_ok / max(1, dec), 4)}


def eval_balanced(scale, on_th, off_th, view="rear", kind="clean"):
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    p = params_for(scale, on_th, off_th)
    on_ok = off_ok = 0
    for it in man["items"]:
        for suf, truth in (("on", "on"), ("off", "off")):
            fp = BAL_DIR / "pairs" / f"{it['id']}_{suf}.png"
            if not fp.exists():
                continue
            img = L.degrade(L.read_image(fp), kind)
            x1, y1, x2, y2 = it["box"]
            crop = L.crop_with_pad(img, (x1, y1, x2, y2))
            st, _, _ = L.decide(L.lamp_features(crop), view=view, p=p)
            on_ok += (truth == "on" and st == "on")
            off_ok += (truth == "off" and st == "off")
    n = len(man["items"])
    return {"pairs": n, "on_acc": round(on_ok / max(1, n), 4),
            "off_acc": round(off_ok / max(1, n), 4),
            "balanced_acc": round((on_ok + off_ok) / (2 * max(1, n)), 4)}


def main():
    items = load_pairs()
    counts = {}
    for it in items:
        counts[it["split"]] = counts.get(it["split"], 0) + 1
    print("pairs:", len(items), "split:", counts, flush=True)

    # 특징 캐시(clean) — 격자 탐색을 빠르게
    cache = {}
    for it in items:
        for col in ("on", "off"):
            cache[it["key"], col] = L.lamp_features(L.read_image(it[col]))

    val_items = [i for i in items if i["split"] == "val"]
    cal = []
    for scale in (0.6, 0.8, 1.0, 1.2, 1.5):
        for on_th in (0.6, 0.7, 0.8, 0.9, 1.0):
            for off_th in (0.1, 0.2, 0.3, 0.4, 0.5):
                if off_th >= on_th:
                    continue
                m = eval_items(val_items, "clean", scale, on_th, off_th, cache=cache)
                cal.append({"scale": scale, "on_th": on_th, "off_th": off_th,
                            "balanced_acc": m["balanced_acc"], "unknown_rate": m["unknown_rate"],
                            "coverage": m["coverage"], "decisive_acc": m["decisive_acc"]})
    best = max(cal, key=lambda r: (r["balanced_acc"], r["coverage"]))
    print("calibrated:", best, flush=True)

    test_items = [i for i in items if i["split"] == "test"]
    res = {"split": counts, "calibrated": best,
           "top_calibration": sorted(cal, key=lambda r: -r["balanced_acc"])[:5],
           "rule_test": {}, }
    for kind in ("clean", "jpeg", "blur", "dark"):
        res["rule_test"][kind] = eval_items(test_items, kind, best["scale"],
                                            best["on_th"], best["off_th"], cache=cache if kind == "clean" else None)
    res["rule_val"] = eval_items(val_items, "clean", best["scale"], best["on_th"], best["off_th"], cache=cache)
    res["rule_train"] = eval_items([i for i in items if i["split"] == "train"], "clean",
                                   best["scale"], best["on_th"], best["off_th"], cache=cache)
    res["balanced_pairs_rule"] = {k: eval_balanced(best["scale"], best["on_th"], best["off_th"], kind=k)
                                  for k in ("clean", "jpeg")}

    feats, labels, splits, kinds, keys = [], [], [], [], []
    for it in items:
        for col, truth in (("on", 1), ("off", 0)):
            f = cache[it["key"], col]
            if f is None:
                continue
            feats.append([f[k] for k in ("red_ratio", "lower_red_ratio", "red_blob_max",
                                         "red_blob_compact", "white_hot_ratio", "white_blob_max",
                                         "mean_v", "bright_frac", "sharp", "w", "h", "area")])
            labels.append(truth); splits.append(it["split"]); kinds.append(col); keys.append(it["key"])
    np.savez_compressed(RES / "final_pair_features.npz",
                        X=np.array(feats, dtype=np.float32), y=np.array(labels),
                        split=np.array(splits), kind=np.array(kinds), key=np.array(keys))
    (RES / "final_pair_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("calibrated", "rule_test", "balanced_pairs_rule")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
