"""방향 E 실험: 쌍 손실(pairwise ranking)을 추가한 CNN — '등화를 보는' 분류기인가

동기: 일반 대응쌍 0.920 / 램프 통제쌍 0.600 격차. 동일 장면 ON/OFF 쌍의 특징 차이를
크게 벌리도록(쌍 손실) 학습하면 통제쌍 성능이 오르는지 실험한다.

설계
 - 같은 소형 CNN + 128차원 투영 헤드
 - 손실 = BCE(ON/OFF) + λ · max(0, margin − ||proj(on) − proj(off)||)
 - λ ∈ {0, 0.05, 0.2} 3조건, 각 30 epoch
 - 평가: test 94쌍(일반) balanced acc, 램프 통제쌍 20쌍 balanced acc, 감사 통과 부분집합
출력: results/final_pairloss.json, models/lamp_cnn_pairloss_best.pt
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import lamp_features as L
from final_pair_eval_io import load_pairs, BAL_DIR, RES

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
MODELS = ROOT / "models"
SIZE = 96
torch.manual_seed(0); np.random.seed(0); random.seed(0)


def to_tensor(img):
    import cv2
    x = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = x[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def augment(t):
    if random.random() < 0.5:
        t = torch.flip(t, dims=[2])
    if random.random() < 0.7:
        t = torch.clamp(t * random.uniform(0.7, 1.3), 0, 1)
    return t


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.SiLU())
        self.body = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 96),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Linear(96, 128)
        self.head = nn.Linear(96, 1)

    def forward(self, x):
        f = self.body(x)
        return self.head(f).squeeze(1), torch.nn.functional.normalize(self.proj(f), dim=1)


def build(split):
    X, y, keys = [], [], []
    for it in load_pairs():
        if it["split"] != split:
            continue
        for col, lab in (("on", 1.0), ("off", 0.0)):
            img = L.read_image(it[col])
            if img is None:
                continue
            X.append(to_tensor(img)); y.append(lab); keys.append(it["key"])
    return torch.stack(X), torch.tensor(y), keys


def balanced(probs, ys):
    p = (np.asarray(probs) >= 0.5).astype(int); t = np.asarray(ys)
    on = t == 1; off = t == 0
    a = float((p[on] == 1).mean()); b = float((p[off] == 0).mean())
    return round(a, 4), round(b, 4), round((a + b) / 2, 4)


def control_accuracy(model):
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    ps, ys = [], []
    with torch.no_grad():
        for it in man["items"]:
            for suf, truth in (("on", 1), ("off", 0)):
                fp = BAL_DIR / "pairs" / f"{it['id']}_{suf}.png"
                img = L.read_image(fp)
                if img is None:
                    continue
                x1, y1, x2, y2 = it["box"]
                crop = L.crop_with_pad(img, (x1, y1, x2, y2))
                logit, _ = model(to_tensor(crop)[None])
                ps.append(float(torch.sigmoid(logit))); ys.append(truth)
    return balanced(ps, ys)


def train(lam, xtr, ytr, ktr, xva, yva):
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    bce = nn.BCEWithLogitsLoss()
    best = -1; best_state = None
    # 쌍 인덱스
    idx_by_key = {}
    for i, k in enumerate(ktr):
        idx_by_key.setdefault(k, {})[int(ytr[i])] = i
    pair_idx = [(v[1], v[0]) for v in idx_by_key.values() if 0 in v and 1 in v]
    for ep in range(30):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            xb = torch.stack([augment(xtr[j]) for j in b])
            logit, emb = model(xb)
            loss = bce(logit, ytr[b])
            if lam > 0 and pair_idx:
                sel = [pair_idx[random.randrange(len(pair_idx))] for _ in range(min(32, len(pair_idx)))]
                ai = torch.tensor([s[0] for s in sel]); bi = torch.tensor([s[1] for s in sel])
                ea = torch.stack([augment(xtr[j]) for j in ai]); eb = torch.stack([augment(xtr[j]) for j in bi])
                _, pa = model(ea); _, pb = model(eb)
                dist = (pa - pb).pow(2).sum(1).sqrt()
                loss = loss + lam * torch.clamp(0.6 - dist, min=0).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(xva)[0]).numpy()
        _, _, bal = balanced(pv, yva.numpy())
        if bal > best:
            best = bal; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def main():
    xtr, ytr, ktr = build("train")
    xva, yva, _ = build("val")
    xte, yte, _ = build("test")
    out = {}
    for lam in (0.0, 0.05, 0.2):
        model, val_bal = train(lam, xtr, ytr, ktr, xva, yva)
        with torch.no_grad():
            pt = torch.sigmoid(model(xte)[0]).numpy()
        on_a, off_a, bal = balanced(pt, yte.numpy())
        c_on, c_off, c_bal = control_accuracy(model)
        out[f"lambda_{lam}"] = {"val_bal": val_bal, "test": {"on_acc": on_a, "off_acc": off_a,
                                                             "balanced_acc": bal},
                                "control": {"on_acc": c_on, "off_acc": c_off,
                                            "balanced_acc": c_bal}}
        print(lam, json.dumps(out[f"lambda_{lam}"], ensure_ascii=False), flush=True)
        if lam == 0.2:
            torch.save(model.state_dict(), MODELS / "lamp_cnn_pairloss_best.pt")
    (RES / "final_pairloss.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
