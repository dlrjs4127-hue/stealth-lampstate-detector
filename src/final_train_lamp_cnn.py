"""최종 등화 상태 분류 CNN 학습 (차량 단위 누수 없는 분할) + ONNX export

- 데이터: 실차 ON/OFF 대응쌍(628쌍) — final_pair_eval.py와 동일한 그룹 분할 사용
- 모델: 소형 CNN(96x96, 4 conv block + GAP + FC), CPU에서 학습 가능한 크기
- 지표: test(94쌍) balanced accuracy, ON/OFF 정확도, deadband 적용 시 UNKNOWN 비율
- 산출: models/lamp_cnn_best.pt, models/lamp_cnn_96.onnx, results/final_lamp_cnn.json
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lamp_features as L
from final_pair_eval import load_pairs

OUT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
MODELS = OUT / "models"; MODELS.mkdir(exist_ok=True)
RES = OUT / "results"; RES.mkdir(exist_ok=True)
SIZE = 96
torch.manual_seed(0); np.random.seed(0); random.seed(0)


def to_tensor(img):
    img = L.degrade(img, "clean")
    x = L.cv2.resize(img, (SIZE, SIZE), interpolation=L.cv2.INTER_AREA)
    x = x[:, :, ::-1].astype(np.float32) / 255.0          # BGR → RGB
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def augment(t):
    if random.random() < 0.5:
        t = torch.flip(t, dims=[2])
    if random.random() < 0.7:
        t = torch.clamp(t * random.uniform(0.7, 1.3), 0, 1)
    if random.random() < 0.3:
        t = torch.clamp(t + random.uniform(-0.06, 0.06), 0, 1)
    return t


class LampCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o, s=2):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.BatchNorm2d(o), nn.SiLU())
        self.net = nn.Sequential(
            blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 96),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, 1))
    def forward(self, x):
        return self.net(x).squeeze(1)


def build_cache(items, split):
    X, y = [], []
    for it in items:
        if it["split"] != split:
            continue
        for col, lab in (("on", 1.0), ("off", 0.0)):
            img = L.read_image(it[col])
            if img is None:
                continue
            X.append(to_tensor(img)); y.append(lab)
    return torch.stack(X), torch.tensor(y)


def metrics(p, t, lo=0.5, hi=0.5):
    pred = (p >= 0.5).astype(int)
    on = t == 1; off = t == 0
    on_acc = float((pred[on] == 1).mean()); off_acc = float((pred[off] == 0).mean())
    unk = float((((p > lo) & (p < hi))).mean()) if hi > lo else 0.0
    return {"n": int(len(t)), "on_acc": round(on_acc, 4), "off_acc": round(off_acc, 4),
            "balanced_acc": round((on_acc + off_acc) / 2, 4), "unknown_rate": round(unk, 4)}


def main():
    items = load_pairs()
    xtr, ytr = build_cache(items, "train")
    xva, yva = build_cache(items, "val")
    xte, yte = build_cache(items, "test")
    print("sizes", len(xtr), len(xva), len(xte), flush=True)

    model = LampCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    bce = nn.BCEWithLogitsLoss()
    best = -1.0
    t0 = time.time()
    for ep in range(30):
        model.train()
        idx = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]
            xb = torch.stack([augment(xtr[j]) for j in b])
            loss = bce(model(xb), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(xva)).numpy()
        m = metrics(pva, yva.numpy())
        if m["balanced_acc"] > best:
            best = m["balanced_acc"]
            torch.save(model.state_dict(), MODELS / "lamp_cnn_best.pt")
        print(f"ep{ep:02d} loss={tot/len(xtr):.4f} val_bal={m['balanced_acc']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt"))
    model.eval()
    with torch.no_grad():
        pte = torch.sigmoid(model(xte)).numpy()
        pva = torch.sigmoid(model(xva)).numpy()
        ptr = torch.sigmoid(model(xtr)).numpy()
    res = {
        "size": SIZE, "epochs": 30,
        "train": metrics(ptr, ytr.numpy()), "val": metrics(pva, yva.numpy()),
        "test": metrics(pte, yte.numpy()),
        "test_3class": metrics(pte, yte.numpy(), lo=0.30, hi=0.70),
        "train_seconds": round(time.time() - t0, 1),
    }
    (RES / "final_lamp_cnn.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)

    # ONNX export (배포용, 96x96 고정)
    dummy = torch.zeros(1, 3, SIZE, SIZE)
    torch.onnx.export(model, dummy, MODELS / "lamp_cnn_96.onnx",
                      input_names=["input"], output_names=["logit"],
                      opset_version=17, dynamo=False)
    print("onnx saved", (MODELS / "lamp_cnn_96.onnx").stat().st_size, flush=True)


if __name__ == "__main__":
    main()
