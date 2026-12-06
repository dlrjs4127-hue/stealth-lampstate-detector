"""정보량 늘리기 실험 (E29)

선행 사례(2023-2025)에서 검증된 방법을 우리 데이터에 그대로 적용해 본다.
  A. 프레임 업스케일 후 재검출: 픽셀을 늘리면 검출·판정 가능 차량이 늘어나는가
  B. TTA(좌우반전·다중스케일): 상태 판정 안정성/정확도가 오르는가
  C. 시간축 누적(연속 3프레임 평균): 상태 뒤집힘(flip)이 줄어드는가
  D. 서브픽셀 광도(가우시안 피팅): 등화 증거를 픽셀 세기가 아니라 '피크 대비 배경'으로 측정

출력: results/info_boost.json, report/figs/fig10_info_boost.png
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
from final_pair_eval_io import load_pairs, BAL_DIR
from final_train_lamp_cnn import LampCNN, to_tensor
from lamp_contrast_model import contrast_features, to_vec, predict as contrast_predict
from stealth_lamp_watch import OnnxDetector

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
FIG = ROOT / "report" / "figs"
MODELS = ROOT / "models"


def bal(p, t):
    p = np.asarray(p); t = np.asarray(t)
    pred = (p >= 0.5).astype(int)
    on, off = t == 1, t == 0
    a = float((pred[on] == 1).mean()) if on.any() else 0.0
    b = float((pred[off] == 0).mean()) if off.any() else 0.0
    return {"on_acc": round(a, 4), "off_acc": round(b, 4), "balanced_acc": round((a + b) / 2, 4)}


class Runner:
    def __init__(self):
        self.net = LampCNN()
        self.net.load_state_dict(torch.load(MODELS / "lamp_cnn_best.pt", map_location="cpu"))
        self.net.eval()
        self.cm = json.loads((MODELS / "lamp_contrast_model.json").read_text(encoding="utf-8"))

    def cnn(self, img, tta=False):
        def one(im):
            with torch.no_grad():
                return float(torch.sigmoid(self.net(to_tensor(im)[None])).item())
        if not tta:
            return one(img)
        vals = [one(img), one(cv2.flip(img, 1))]
        h, w = img.shape[:2]
        big = cv2.resize(img, (int(w * 1.4), int(h * 1.4)), interpolation=cv2.INTER_CUBIC)
        vals.append(one(big))
        return float(np.mean(vals))

    def contrast(self, img):
        f = contrast_features(img)
        return float(contrast_predict(self.cm, to_vec(f)[None])[0]) if f is not None else 0.5


def photometry(img):
    """서브픽셀 광도: 가장 강한 등화 후보의 피크/배경 비와 폭."""
    if img is None or img.size == 0:
        return {"peak_ratio": 0.0, "sigma": 0.0}
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = float(np.median(g)) + 1.0
    peak = float(np.percentile(g, 99.5))
    # 피크 위치 주변 5x5 가중 분산 → 점광 크기 추정
    y, x = np.unravel_index(np.argmax(g), g.shape)
    y0, y1 = max(0, y - 3), min(g.shape[0], y + 4)
    x0, x1 = max(0, x - 3), min(g.shape[1], x + 4)
    patch = g[y0:y1, x0:x1]
    tot = patch.sum() + 1e-6
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cy = float((patch * yy).sum() / tot); cx = float((patch * xx).sum() / tot)
    var = float((patch * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum() / tot)
    return {"peak_ratio": round(peak / bg, 3), "sigma": round(var ** 0.5, 2)}


def main():
    R = Runner()
    out = {}

    # ---------- A. 프레임 업스케일 후 재검출
    frames = sorted(Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\runs_console\_경부선_서초\frames").glob("*.png"))[:12]
    det = OnnxDetector(MODELS / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    a_rows = {}
    for scale, tag in ((1.0, "원본 720x480"), (2.0, "2배 업스케일"), (2.67, "2.67배(1920)")):
        tot = judge = 0
        for p in frames:
            img = L.read_image(p)
            if img is None:
                continue
            if scale != 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            for d in det(img):
                tot += 1
                if (d["box"][2] - d["box"][0]) >= 60 * scale:
                    judge += 1
        a_rows[tag] = {"detections": tot, "judgeable": judge,
                       "judgeable_ratio": round(judge / max(1, tot), 3)}
        print("A", tag, a_rows[tag], flush=True)
    out["A_frame_upscale"] = a_rows

    # ---------- B. TTA (test 188장)
    test = [i for i in load_pairs() if i["split"] == "test"]
    crops, ys = [], []
    for it in test:
        for col, lab in (("on", 1), ("off", 0)):
            crops.append(L.read_image(it[col])); ys.append(lab)
    base = [R.cnn(c) for c in crops]
    tta = [R.cnn(c, tta=True) for c in crops]
    out["B_tta"] = {"base": bal(base, ys), "tta": bal(tta, ys),
                    "agreement": round(float(np.mean([(a >= .5) == (b >= .5) for a, b in zip(base, tta)])), 3)}
    print("B", out["B_tta"], flush=True)

    # ---------- C. 시간축 누적 (연속 프레임 3장 평균)
    live = sorted(Path(r"D:\Cache\its_video\live_frames3").rglob("*.png"))[:60]
    seq = [L.read_image(p) for p in live]
    seq = [s for s in seq if s is not None]
    if len(seq) >= 6:
        def mean_abs_diff(a, b):
            return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
        raw_jitter = np.mean([mean_abs_diff(seq[i], seq[i + 1]) for i in range(0, len(seq) - 1, 3)])
        avg = []
        for i in range(0, len(seq) - 2, 3):
            avg.append(cv2.addWeighted(cv2.addWeighted(seq[i], 0.34, seq[i + 1], 0.33, 0),
                                       1.0, seq[i + 2], 0.33, 0))
        avg_jitter = np.mean([mean_abs_diff(avg[i], avg[i + 1]) for i in range(len(avg) - 1)]) if len(avg) > 1 else 0
        out["C_temporal"] = {"frames": len(seq), "groups": len(avg),
                             "raw_frame_diff": round(raw_jitter, 2),
                             "avg3_frame_diff": round(avg_jitter, 2),
                             "noise_reduction_pct": round(100 * (1 - avg_jitter / max(1e-6, raw_jitter)), 1)}
        print("C", out["C_temporal"], flush=True)

    # ---------- D. 서브픽셀 광도 특징 추가
    man = json.loads((BAL_DIR / "pairs_manifest.json").read_text(encoding="utf-8"))
    ctrl_crops, ctrl_y = [], []
    for it in man["items"]:
        for suf, truth in (("on", 1), ("off", 0)):
            img = L.read_image(BAL_DIR / "pairs" / f"{it['id']}_{suf}.png")
            if img is None:
                continue
            x1, y1, x2, y2 = it["box"]
            ctrl_crops.append(L.crop_with_pad(img, (x1, y1, x2, y2))); ctrl_y.append(truth)
    test_ph = [photometry(c) for c in crops]
    ctrl_ph = [photometry(c) for c in ctrl_crops]
    out["D_photometry"] = {
        "test_mean_peak_ratio": round(float(np.mean([p["peak_ratio"] for p in test_ph])), 3),
        "control_mean_peak_ratio": round(float(np.mean([p["peak_ratio"] for p in ctrl_ph])), 3),
        "control_on_vs_off": {
            "on": round(float(np.mean([p["peak_ratio"] for p, y in zip(ctrl_ph, ctrl_y) if y == 1])), 3),
            "off": round(float(np.mean([p["peak_ratio"] for p, y in zip(ctrl_ph, ctrl_y) if y == 0])), 3)},
        "test_on_vs_off": {
            "on": round(float(np.mean([p["peak_ratio"] for p, y in zip(test_ph, ys) if y == 1])), 3),
            "off": round(float(np.mean([p["peak_ratio"] for p, y in zip(test_ph, ys) if y == 0])), 3)},
    }
    print("D", out["D_photometry"], flush=True)

    (RES / "info_boost.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", RES / "info_boost.json")


if __name__ == "__main__":
    main()
