"""확장 후보 검증 1: ① 비지도 이상탐지(정상=점등, 이상=소등) ② 화질 게이팅

아이디어
 - 점등(ON) 크롭만 '정상'으로 보고 DINOv2 특징의 가우시안 분포를 적합한다.
   소등(OFF) 크롭은 이 분포에서 벗어난 정도(Mahalanobis 거리)로 점수를 매긴다.
   → 소등 라벨을 학습에 쓰지 않고도 '램프 없는 차'를 이상으로 잡을 수 있는지 확인(라벨 부재 문제 우회).
 - 화질 지표(밝기·대비·선명도·엔트로피)로 판정 신뢰도를 게이팅할 수 있는지 확인.
"""
import csv, json
from pathlib import Path
import cv2, numpy as np, torch

PAIR = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4\data\synthesis\paired_night_aug_v1\run_20261103_v1")
OUT = Path(r"D:\Cache\stealth_w4\extend2")
OUT.mkdir(parents=True, exist_ok=True)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

def rd(p): return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)

def to_tensor(img, size=224):
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    x = (x - MEAN)/STD
    return torch.from_numpy(x.transpose(2, 0, 1))

rows = list(csv.DictReader(open(PAIR/"AUGMENTED_PAIRS.csv", encoding="utf-8-sig")))
samples = []
for i, r in enumerate(rows):
    for col, lab in (("on_image_relpath", 1), ("off_image_relpath", 0)):
        p = PAIR/"images"/Path(r[col]).name
        if p.exists(): samples.append((p, lab, r["source_parent_id"], i))
groups = sorted({s[2] for s in samples})
val_groups = set(groups[::7])
train = [s for s in samples if s[2] not in val_groups]
val = [s for s in samples if s[2] in val_groups]
print("train", len(train), "val", len(val))

device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()

@torch.no_grad()
def feats(items):
    out, keep = [], []
    for p, lab, g, idx in items:
        img = rd(p)
        if img is None or min(img.shape[:2]) < 12:
            continue
        x = to_tensor(img).unsqueeze(0).to(device)
        out.append(model(x).cpu().numpy().ravel().astype(np.float32))
        keep.append((p, lab))
    return np.stack(out), keep

Xtr, ktr = feats(train)
Xva, kva = feats(val)
ytr = np.array([k[1] for k in ktr]); yva = np.array([k[1] for k in kva])

# 정상(ON)만으로 가우시안 적합
on = Xtr[ytr == 1]
mu = on.mean(0)
cov = np.cov(on.T) + np.eye(on.shape[1]) * 1e-3
inv = np.linalg.pinv(cov)
def mahal(X):
    d = X - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)

s_on = mahal(Xva[yva == 1]); s_off = mahal(Xva[yva == 0])
def auroc(pos, neg):
    # pos=이상(OFF) 점수, neg=정상(ON) 점수
    a = np.concatenate([pos, neg]); r = a.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg)))
auc = auroc(s_off, s_on)
thr = np.percentile(s_on, 95)
res_anom = {
    "n_on_val": int((yva == 1).sum()), "n_off_val": int((yva == 0).sum()),
    "auroc_off_vs_on": round(auc, 4),
    "threshold_on_p95": float(thr),
    "off_flagged_rate_at_p95": round(float((s_off > thr).mean()), 4),
    "on_false_alert_rate_at_p95": round(float((s_on > thr).mean()), 4),
    "mahal_mean_on": round(float(s_on.mean()), 2), "mahal_mean_off": round(float(s_off.mean()), 2),
}

# 화질 게이팅: 규칙 판정 + 화질 지표
def lamp_rule(crop):
    h, w = crop.shape[:2]
    if h < 8 or w < 8: return None
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) > 18) & (r > 65)
    low = red[int(h*0.5):, :]
    m = (red.astype(np.uint8))*255
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    blob = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = float(((hsv[:, :, 2] > 205) & (hsv[:, :, 1] < 75)).mean())
    return float((low.mean() >= 0.004) or (blob >= 32 and red.mean() >= 0.002) or (white >= 0.05))

def quality(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hist = cv2.calcHist([g.astype(np.uint8)], [0], None, [32], [0, 256]).ravel()
    p = hist/hist.sum(); p = p[p > 0]
    return {"bright": float(g.mean()), "contrast": float(g.std()),
            "sharp": float(cv2.Laplacian(g, cv2.CV_32F).var()),
            "entropy": float(-(p*np.log2(p)).sum())}

qrows = []
for p, lab in kva:
    img = rd(p)
    if img is None or min(img.shape[:2]) < 12: continue
    st = lamp_rule(img); q = quality(img)
    qrows.append({**q, "truth": lab, "pred": st, "ok": int(st == lab)})

q = {k: np.array([r[k] for r in qrows]) for k in ("bright", "contrast", "sharp", "entropy")}
ok = np.array([r["ok"] for r in qrows])
gating = {}
for name in ("sharp", "entropy", "bright"):
    v = q[name]
    med = float(np.median(v))
    for side in ("low", "high"):
        mask = (v < med) if side == "low" else (v >= med)
        gating[f"{name}_{side}"] = {"acc": round(float(ok[mask].mean()), 4), "n": int(mask.sum()),
                                    "thr": round(med, 2)}
# 화질 상·하위 20% 구간 정확도
for name in ("sharp", "entropy", "bright"):
    v = q[name]
    lo, hi = np.percentile(v, [20, 80])
    gating[f"{name}_bottom20"] = {"acc": round(float(ok[v <= lo].mean()), 4), "n": int((v <= lo).sum()), "thr": round(float(lo), 2)}
    gating[f"{name}_top20"] = {"acc": round(float(ok[v >= hi].mean()), 4), "n": int((v >= hi).sum()), "thr": round(float(hi), 2)}

res = {"anomaly_dino_unsupervised": res_anom, "rule_overall_acc_val": round(float(ok.mean()), 4),
       "quality_gating": gating}
(OUT / "extend2_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
