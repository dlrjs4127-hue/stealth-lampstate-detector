"""번호판 검출 모델 비교 (가리기용) — 세 후보를 같은 프레임에서 평가

목적: 개인정보 마스킹 정확도를 높이기 위해 번호판 '검출'만 쓴다(문자 판독은 하지 않는다).
평가: ITS 720x480(번호판 3~5px) / 근접 주행영상 2560x1440 두 조건에서 검출 수와 박스 크기.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from stealth_lamp_watch import OnnxDetector

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
CANDIDATES = {
    "korean_v1": r"D:\Cache\plate_models\plate_kr_v1.onnx",
    "yolov8n_lpd": r"D:\Cache\plate_models\plate_y8n.onnx",
    "yolov11n_lpd": r"D:\Cache\plate_models\plate_y11n.onnx",
}


def probe(frames, imgsz, conf=0.25):
    det = OnnxDetector(path, imgsz=imgsz, conf=conf) if False else None
    return None


def run(path, frames, imgsz, conf=0.25):
    det = OnnxDetector(path, imgsz=imgsz, conf=conf)
    out = []
    for p in frames:
        img = L.read_image(p)
        if img is None:
            continue
        ds = det(img)
        out.append({"frame": Path(p).name, "plates": len(ds),
                    "sizes": [[d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]] for d in ds][:5],
                    "scores": [round(d["score"], 2) for d in ds][:5]})
    return out


def main():
    its = sorted(Path(r"D:\Cache\its_night\2026-12-04_2000").rglob("frame_*.png"))[:8]
    close = sorted(glob.glob(r"D:\Cache\its_video\vrsd_probe\*.png"))[:6]
    res = {"its_frames": len(its), "close_frames": len(close), "models": {}}
    for name, path in CANDIDATES.items():
        if not Path(path).exists():
            res["models"][name] = {"error": "missing"}
            continue
        import onnxruntime as ort
        _s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        _shape = _s.get_inputs()[0].shape
        sz = _shape[2] if isinstance(_shape[2], int) else 640
        its_r = run(path, its, sz)
        close_r = run(path, close, sz)
        res["models"][name] = {
            "its": {"frames_with_plate": sum(1 for r in its_r if r["plates"] > 0),
                    "plates_total": sum(r["plates"] for r in its_r)},
            "close": {"frames_with_plate": sum(1 for r in close_r if r["plates"] > 0),
                      "plates_total": sum(r["plates"] for r in close_r),
                      "sample": close_r[:3]},
        }
        print(name, json.dumps(res["models"][name], ensure_ascii=False)[:300], flush=True)
    (ROOT / "results" / "plate_model_compare.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
