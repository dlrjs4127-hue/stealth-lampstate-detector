"""CLIP 마지막 블록 + 헤드 부분 파인튜닝 (E36, CPU 제한)

목적: 선형 프로브(0.9947 test / 0.500 통제쌍)를 넘어, 등화 의존성을 개선할 수 있는가.
설정: 마지막 transformer block + projection head 만 학습(나머지 동결), 224px, 2 epoch, 600장 subset.
CPU 제약 때문에 전체 학습은 비현실적이라는 것을 실측으로 남긴다.

출력: results/clip_finetune.json, models/clip_ft_head.pt
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lamp_features as L
from final_pair_eval_io import load_pairs

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
WEIGHTS = Path(r"D:\Cache\plate_models\clip_torch\pytorch_model.bin")
OUT = ROOT / "results" / "clip_finetune.json"
MODELS = ROOT / "models"


def main():
    out = {"weights": str(WEIGHTS), "exists": WEIGHTS.exists()}
    if not WEIGHTS.exists():
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("no weights"); return
    try:
        from transformers import CLIPVisionConfig, CLIPVisionModel
    except Exception as e:
        out["error"] = f"transformers 미설치: {type(e).__name__}"
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(out["error"]); return

    t0 = time.time()
    cfg_dir = WEIGHTS.parent
    full_cfg = json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
    vis_cfg = CLIPVisionConfig(**full_cfg["vision_config"])
    vis = CLIPVisionModel(vis_cfg)
    sd = torch.load(WEIGHTS, map_location="cpu")
    vis_sd = {k[len("vision_model."):]: v for k, v in sd.items() if k.startswith("vision_model.")}
    missing, unexpected = vis.load_state_dict(vis_sd, strict=False)
    out["load_missing"] = len(missing); out["load_unexpected"] = len(unexpected)
    for p in vis.parameters():
        p.requires_grad = False
    for p in vis.encoder.layers[-1].parameters():
        p.requires_grad = True
    for p in vis.post_layernorm.parameters():
        p.requires_grad = True
    head = nn.Linear(vis.config.hidden_size, 1)
    params = [p for p in vis.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=5e-5)
    bce = nn.BCEWithLogitsLoss()

    items = [i for i in load_pairs() if i["split"] == "train"]
    rng = np.random.default_rng(0)
    rng.shuffle(items)
    items = items[:300]                      # CPU 제약: 300쌍 = 600장
    imgs, ys = [], []
    for it in items:
        for col, lab in (("on", 1.0), ("off", 0.0)):
            img = L.read_image(it[col])
            if img is None:
                continue
            imgs.append(img); ys.append(lab)

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

    def batch_tensors(idx):
        xs = []
        for i in idx:
            import cv2
            im = cv2.resize(imgs[i], (224, 224), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(im[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
            xs.append((x - mean) / std)
        return torch.stack(xs), torch.tensor([ys[i] for i in idx])

    out.update({"train_images": len(imgs), "epochs": 2, "lr": 5e-5,
                "frozen": "all but last encoder layer + post_layernorm"})
    t_start = time.time()
    for ep in range(2):
        perm = rng.permutation(len(imgs))
        tot = 0.0
        for i in range(0, len(perm), 8):
            idx = perm[i:i + 8]
            xb, yb = batch_tensors(idx)
            feats = vis(xb).pooler_output
            logits = head(feats).squeeze(1)
            loss = bce(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        out[f"epoch_{ep+1}_loss"] = round(tot / len(imgs), 4)
        out[f"epoch_{ep+1}_seconds"] = round(time.time() - t_start, 1)
        print(ep + 1, out[f"epoch_{ep+1}_loss"], out[f"epoch_{ep+1}_seconds"], flush=True)
    # ---------- 평가 (test / 저조도 / 통제쌍)
    def eval_set(pairs_list, scale=1.0):
        xs, ys = [], []
        import cv2
        for img, lab in pairs_list:
            if img is None:
                continue
            if scale != 1.0:
                img = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
            im = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(im[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
            xs.append((x - mean) / std); ys.append(lab)
        probs = []
        vis.eval()
        with torch.no_grad():
            for i in range(0, len(xs), 16):
                xb = torch.stack(xs[i:i + 16])
                logits = head(vis(xb).pooler_output).squeeze(1)
                probs.extend(torch.sigmoid(logits).tolist())
        p = np.array(probs) >= 0.5
        t = np.array(ys)
        on = t == 1; off = t == 0
        a = float((p[on] == 1).mean()) if on.any() else 0.0
        b = float((p[off] == 0).mean()) if off.any() else 0.0
        return {"on_acc": round(a, 4), "off_acc": round(b, 4), "balanced_acc": round((a + b) / 2, 4)}

    test_pairs, ctrl_pairs = [], []
    for it in load_pairs():
        if it["split"] == "test":
            for col, lab in (("on", 1), ("off", 0)):
                test_pairs.append((L.read_image(it[col]), lab))
    man = json.loads((Path(r"D:\Cache\stealth_w4\pairs108") / "pairs_manifest.json").read_text(encoding="utf-8"))
    for it in man["items"]:
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(Path(r"D:\Cache\stealth_w4\pairs108\pairs") / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            ctrl_pairs.append((L.crop_with_pad(img, (x1, y1, x2, y2)), truth))

    out["test"] = eval_set(test_pairs)
    out["test_dark_0.4"] = eval_set(test_pairs, 0.4)
    out["control"] = eval_set(ctrl_pairs)
    print("eval", out["test"], out["control"], flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"head": head.state_dict(), "vision": vis.state_dict()}, MODELS / "clip_ft.pt")
    print("done", json.dumps(out, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
