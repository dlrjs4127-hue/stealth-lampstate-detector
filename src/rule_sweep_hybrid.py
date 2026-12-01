"""규칙 임계값 스윕 + 규칙/CNN 하이브리드 비교 (교수님 제안 검증)
- 규칙: 붉은 등화 증거(하단 붉은 비율, 최대 붉은 블롭) + 전조등 흰 점광
- CNN: 기존 YOLOv8n-cls (합성 혼합 학습)
- 비교: 실제 ON/OFF 대응쌍(val) / 램프 균형쌍(램프만 차이)
"""
import csv, itertools, json
from pathlib import Path
import numpy as np, cv2
import ultralytics.utils as uu, ultralytics.utils.checks as chk
uu.ONLINE = False; chk.check_font = lambda *a, **k: None
from ultralytics import YOLO

PAIR = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4\data\synthesis\paired_night_aug_v1\run_20261103_v1")
BAL = Path(r"D:\Cache\stealth_w4\pairs108\pairs")
CNN = Path(r"D:\Cache\stealth_w4\final2\runs\s2\weights\best.pt")
OUT = Path(r"D:\Cache\stealth_w4\rule_lamp")
OUT.mkdir(parents=True, exist_ok=True)

def rd(p): return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)

def feats(crop):
    h, w = crop.shape[:2]
    if h < 8 or w < 8: return None
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) > 18) & (r > 65)
    low = red[int(h * 0.5):, :]
    mask = (red.astype(np.uint8)) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    max_blob = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = float(((hsv[:, :, 2] > 205) & (hsv[:, :, 1] < 75)).mean())
    return {"red": float(red.mean()), "low": float(low.mean()), "blob": max_blob, "white": white}

def collect_pairs():
    rows = list(csv.DictReader(open(PAIR / "AUGMENTED_PAIRS.csv", encoding="utf-8-sig")))
    out = []
    for i, r in enumerate(rows):
        if i % 7 != 0: continue
        for col, truth in (("on_image_relpath", "on"), ("off_image_relpath", "off")):
            p = PAIR / "images" / Path(r[col]).name
            if p.exists():
                img = rd(p)
                if img is not None: out.append((img, truth))
    return out

def collect_bal():
    man = json.loads(Path(r"D:\Cache\stealth_w4\pairs108\pairs_manifest.json").read_text(encoding="utf-8"))
    out = []
    for it in man["items"]:
        img_path = BAL / f"{it['id']}_on.png"
        for suf, truth in (("on", "on"), ("off", "off")):
            p = BAL / f"{it['id']}_{suf}.png"
            if not p.exists(): continue
            img = rd(p)
            if img is None: continue
            x1, y1, x2, y2 = it["box"]
            pad = int(0.10 * max(x2 - x1, y2 - y1))
            crop = img[max(0, y1-pad):min(img.shape[0], y2+pad), max(0, x1-pad):min(img.shape[1], x2+pad)]
            out.append((crop, truth))
    return out

real = collect_pairs()
bal = collect_bal()
print("real pairs", len(real), "balanced crops", len(bal))

cnn = YOLO(str(CNN))
names = cnn.names
off_idx = [k for k, v in names.items() if v == "off"][0]

def cnn_p_off(crop):
    pr = cnn.predict(crop, imgsz=160, device=0, verbose=False, workers=0)[0].probs
    return float(pr.data[off_idx])

def score(samples, rule):
    on_ok = off_ok = n_on = n_off = 0
    for crop, truth in samples:
        st = rule(feats(crop))
        if truth == "on":
            n_on += 1; on_ok += (st == "on")
        else:
            n_off += 1; off_ok += (st == "off")
    return {"on_acc": round(on_ok / max(1, n_on), 4), "off_acc": round(off_ok / max(1, n_off), 4),
            "balanced_acc": round((on_ok / max(1, n_on) + off_ok / max(1, n_off)) / 2, 4),
            "n_on": n_on, "n_off": n_off}

# 1) 임계값 스윕
sweep = []
for low_th, blob_th, red_th, white_th in itertools.product([0.004, 0.008, 0.012, 0.02], [4, 8, 16, 32], [0.002, 0.004, 0.008], [0.02, 0.05]):
    def rule(f, low_th=low_th, blob_th=blob_th, red_th=red_th, white_th=white_th):
        if f is None: return "unknown"
        red_ev = (f["low"] >= low_th) or (f["blob"] >= blob_th and f["red"] >= red_th)
        return "on" if (red_ev or f["white"] >= white_th) else "off"
    r_real = score(real, rule); r_bal = score(bal, rule)
    sweep.append({"params": [low_th, blob_th, red_th, white_th], "real": r_real, "balanced": r_bal,
                  "sum_bal": r_real["balanced_acc"] + r_bal["balanced_acc"]})
sweep.sort(key=lambda x: -x["sum_bal"])
best = sweep[0]

# 2) 최적 규칙으로 CNN과 하이브리드 비교
p = best["params"]
def rule_best(f):
    if f is None: return "unknown"
    red_ev = (f["low"] >= p[0]) or (f["blob"] >= p[1] and f["red"] >= p[2])
    return "on" if (red_ev or f["white"] >= p[3]) else "off"

def hybrid(samples, mode, tau=0.5):
    on_ok = off_ok = n_on = n_off = 0
    for crop, truth in samples:
        r_st = rule_best(feats(crop))
        c_off = cnn_p_off(crop)
        c_st = "off" if c_off >= tau else "on"
        if mode == "rule": st = r_st
        elif mode == "cnn": st = c_st
        elif mode == "or_on": st = "on" if (r_st == "on" or c_st == "on") else "off"
        else: st = "on" if (r_st == "on" and c_st == "on") else "off"
        if truth == "on": n_on += 1; on_ok += (st == "on")
        else: n_off += 1; off_ok += (st == "off")
    return {"mode": mode, "on_acc": round(on_ok / max(1, n_on), 4), "off_acc": round(off_ok / max(1, n_off), 4),
            "balanced_acc": round((on_ok / max(1, n_on) + off_ok / max(1, n_off)) / 2, 4)}

res = {
    "best_rule_params": {"low_th": p[0], "blob_th": p[1], "red_th": p[2], "white_th": p[3]},
    "real_pairs": {m: hybrid(real, m) for m in ("rule", "cnn", "or_on", "and_on")},
    "balanced_pairs": {m: hybrid(bal, m) for m in ("rule", "cnn", "or_on", "and_on")},
    "sweep_top5": [{k: s[k] for k in ("params", "real", "balanced", "sum_bal")} for s in sweep[:5]],
}
(OUT / "rule_sweep.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
