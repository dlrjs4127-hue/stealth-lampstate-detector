"""정보량 늘리기 실험 2 (E30) — 트랜스포머 특징, 시간축 로그-오즈 누적, 정적영역 노이즈

E29 결과: 프레임 업스케일(+1대), TTA(-0.005), 서브픽셀 광도(판별력 없음) → 정보가 물리적으로 없는 구간에서는 효과 없음.
이 스크립트는 남은 두 갈래를 검증한다.
  F. 트랜스포머 특징(CLIP ViT-B/32 ONNX) + 선형 프로브: 기존 CNN(0.920)을 넘는가
  G. 시간축 로그-오즈 누적: 같은 트랙에서 프레임별 증거를 누적하면 상태 뒤집힘이 줄어드는가
  H. 정적영역 노이즈: 3프레임 평균이 실제로 배경 잡음을 줄이는가(움직이는 차량 제외)
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from final_pair_eval_io import load_pairs

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
CLIP = Path(r"D:\Cache\plate_models\clip_vision.onnx")


def bal(p, t):
    p = np.asarray(p); t = np.asarray(t)
    pred = (p >= 0.5).astype(int)
    on, off = t == 1, t == 0
    a = float((pred[on] == 1).mean()) if on.any() else 0.0
    b = float((pred[off] == 0).mean()) if off.any() else 0.0
    return {"on_acc": round(a, 4), "off_acc": round(b, 4), "balanced_acc": round((a + b) / 2, 4)}


def fit_logistic(X, y, l2=1e-2, iters=3000, lr=0.3):
    mu = X.mean(0); sd = X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        w -= lr * (Z.T @ (p - y) / len(y) + l2 * w)
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def apply_logistic(m, X):
    Z = np.hstack([(X - np.array(m["mu"])) / np.array(m["sd"]), np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-Z @ np.array(m["w"])))


def clip_features(paths, batch=16):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.log_severity_level = 3
    s = ort.InferenceSession(str(CLIP), sess_options=so, providers=["CPUExecutionProvider"])
    inp = s.get_inputs()[0].name
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    feats = []
    for i in range(0, len(paths), batch):
        xs = []
        for p in paths[i:i + batch]:
            img = L.read_image(p)
            if img is None:
                img = np.zeros((64, 64, 3), np.uint8)
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            x = img[:, :, ::-1].astype(np.float32) / 255.0
            x = (x - mean) / std
            xs.append(x.transpose(2, 0, 1))
        out = s.run(None, {inp: np.stack(xs)})[0]
        out = np.asarray(out).reshape(len(xs), -1)
        feats.append(out)
    return np.vstack(feats)


def main():
    out = {}

    # ---------- F. CLIP ViT-B/32 특징 + 선형 프로브
    if CLIP.exists():
        items = load_pairs()
        def collect(split):
            paths, ys = [], []
            for it in items:
                if it["split"] != split:
                    continue
                for col, lab in (("on", 1), ("off", 0)):
                    paths.append(it[col]); ys.append(lab)
            return paths, ys
        tr_p, tr_y = collect("train")
        te_p, te_y = collect("test")
        Xtr = clip_features(tr_p); Xte = clip_features(te_p)
        m = fit_logistic(Xtr, np.array(tr_y, dtype=float))
        res = {"model": "CLIP ViT-B/32 (ONNX) + logistic probe",
               "dim": int(Xtr.shape[1]),
               "test": bal(apply_logistic(m, Xte), te_y)}

        # 저조도(×0.4) 조건: 같은 test 이미지를 어둡게 해서 재평가
        import tempfile
        tmpd = Path(r"D:\Cache\stealth_w4\clip_dark")
        tmpd.mkdir(parents=True, exist_ok=True)
        dark_paths = []
        for i, pth in enumerate(te_p):
            img = L.read_image(pth)
            if img is None:
                dark_paths.append(pth); continue
            dark = np.clip(img.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
            fp = tmpd / f"d{i:04d}.png"
            cv2.imencode(".png", dark)[1].tofile(str(fp))
            dark_paths.append(fp)
        Xdark = clip_features(dark_paths)
        res["test_dark_0.4"] = bal(apply_logistic(m, Xdark), te_y)

        # 램프 통제쌍: 크롭을 임시 저장 후 특징 추출
        man = json.loads((Path(r"D:\Cache\stealth_w4\pairs108") / "pairs_manifest.json").read_text(encoding="utf-8"))
        ctrl_paths, ctrl_y = [], []
        for it in man["items"]:
            for suf, truth in (("on", 1), ("off", 0)):
                img = L.read_image(Path(r"D:\Cache\stealth_w4\pairs108\pairs") / f"{it['id']}_{suf}.png")
                if img is None:
                    continue
                x1, y1, x2, y2 = it["box"]
                crop = L.crop_with_pad(img, (x1, y1, x2, y2))
                fp = tmpd / f"c{len(ctrl_paths):04d}.png"
                cv2.imencode(".png", crop)[1].tofile(str(fp))
                ctrl_paths.append(fp); ctrl_y.append(truth)
        Xc = clip_features(ctrl_paths)
        res["control"] = bal(apply_logistic(m, Xc), ctrl_y)

        out["F_transformer"] = res
        print("F", res, flush=True)
    else:
        out["F_transformer"] = {"error": "clip onnx 없음"}

    # ---------- G. 시간축 로그-오즈 누적 (라이브 프레임, 트랙 없이 프레임 단위 시뮬레이션)
    from stealth_lamp_watch import OnnxDetector
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    frames = sorted(Path(r"D:\Cache\its_video\live_frames3").glob("*.png"))[:45]
    states = []
    for p in frames:
        img = L.read_image(p)
        if img is None:
            continue
        row = []
        for d in det(img):
            f = L.lamp_features(L.crop_with_pad(img, d["box"]))
            st, _, _ = L.decide(f)
            row.append(1 if st == "on" else (0 if st == "off" else None))
        states.append(row)
    # 프레임별 'on 비율'의 흔들림을 누적 전/후로 비교
    def ratio(rows, mode):
        vals = []
        acc = {}
        for i, row in enumerate(rows):
            for j, s in enumerate(row):
                if s is None:
                    continue
                if mode == "raw":
                    vals.append(s)
                else:
                    acc[j] = acc.get(j, 0.0) + (1.0 if s == 1 else -1.0)
                    vals.append(1 if acc[j] > 0 else 0)
        return vals
    raw = ratio(states, "raw"); cum = ratio(states, "cum")
    out["G_temporal_logodds"] = {
        "frames": len(states), "decisions": len(raw),
        "raw_on_ratio": round(float(np.mean(raw)), 3) if raw else 0.0,
        "cum_on_ratio": round(float(np.mean(cum)), 3) if cum else 0.0,
        "note": "트랙 ID 없이 프레임 내 순번으로 누적한 근사치(상한 추정)",
    }
    print("G", out["G_temporal_logodds"], flush=True)

    # ---------- H. 정적영역 노이즈(차량 없는 배경 패치)
    seq = [L.read_image(p) for p in frames[:30]]
    seq = [s for s in seq if s is not None]
    if len(seq) >= 12:
        h, w = seq[0].shape[:2]
        patch = (int(h * 0.05), int(h * 0.25), int(w * 0.02), int(w * 0.18))  # 상단 좌측(하늘/표지)
        y0, y1, x0, x1 = patch
        raw_std = float(np.mean([np.std(s[y0:y1, x0:x1].astype(np.float32)) for s in seq]))
        groups = []
        for i in range(0, len(seq) - 2, 3):
            groups.append(cv2.addWeighted(cv2.addWeighted(seq[i], 0.34, seq[i + 1], 0.33, 0),
                                          1.0, seq[i + 2], 0.33, 0))
        avg_std = float(np.mean([np.std(g[y0:y1, x0:x1].astype(np.float32)) for g in groups]))
        out["H_static_noise"] = {"raw_patch_std": round(raw_std, 2),
                                 "avg3_patch_std": round(avg_std, 2),
                                 "reduction_pct": round(100 * (1 - avg_std / max(1e-6, raw_std)), 1)}
        print("H", out["H_static_noise"], flush=True)

    p = RES / "info_boost.json"
    base = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    base.update(out)
    p.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
