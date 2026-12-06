"""카메라 자동 프로파일 (E35)

카메라마다 화각·조도·시점이 달라 수동 설정은 금방 어긋난다.
수집 프레임을 보고 ① 관측 게이트(px) ② 시점(rear/front/auto) ③ 상태 모델 ④ 적합성 등급을 자동 산출해
configs/camera_profiles.json 에 병합한다. 콘솔/CLI 는 --profile 로 이 파일을 읽어 자동 적용한다.

사용
    python src/auto_profile.py "D:\\Cache\\its_night\\2026-12-04_2000"
    python src/auto_profile.py "D:\\Cache\\its_night\\2026-12-04_2000" --dry
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from observability import analyze, grade_advice
from stealth_lamp_watch import OnnxDetector

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
PROFILE = ROOT / "configs" / "camera_profiles.json"


def profile_camera(frames, det):
    """한 카메라 폴더의 프레임들로 프로파일을 계산한다."""
    obs = analyze(frames, det, min_width=60)
    widths, red, white, bright = [], [], [], []
    for p in frames:
        img = L.read_image(p)
        if img is None:
            continue
        bright.append(float(np.mean(img)))
        for d in det(img):
            widths.append(d["box"][2] - d["box"][0])
            f = L.lamp_features(L.crop_with_pad(img, d["box"]))
            if f is None:
                continue
            red.append(f["lower_red_ratio"])
            white.append(f["white_hot_ratio"])
    w = np.array(widths) if widths else np.zeros(0)
    p90 = float(np.percentile(w, 90)) if len(w) else 0.0
    if p90 >= 70:
        gate = 60
    elif p90 >= 55:
        gate = 50
    elif p90 >= 45:
        gate = 40
    else:
        gate = 30
    rear_ratio = 0.0
    if red and white:
        rear_ratio = float(np.mean(np.array(red) > np.array(white)))
    view = "rear" if rear_ratio >= 0.6 else ("front" if rear_ratio <= 0.4 else "auto")
    mean_bright = float(np.mean(bright)) if bright else 0.0
    model = "auto" if mean_bright < 45 else "stack"
    return {
        "min_judge_width": gate,
        "view": view,
        "state_model": model,
        "grade": obs["grade"],
        "judgeable_ratio": obs["judgeable_ratio"],
        "width_p50": obs["width_p50"],
        "width_p90": round(p90, 1),
        "rear_evidence_ratio": round(rear_ratio, 3),
        "mean_brightness": round(mean_bright, 1),
        "advice": grade_advice(obs["grade"]),
        "samples": len(frames),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--dry", action="store_true", help="파일을 쓰지 않고 결과만 출력")
    a = ap.parse_args()
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    base = Path(a.set_dir)
    merged = json.loads(PROFILE.read_text(encoding="utf-8")) if PROFILE.exists() else {}
    out = {}
    for cam in sorted([p for p in base.iterdir() if p.is_dir()]):
        frames = sorted([p for p in cam.rglob("*") if p.suffix.lower() in (".png", ".jpg")])
        if not frames:
            continue
        prof = profile_camera(frames, det)
        out[cam.name] = prof
        merged[cam.name] = {k: prof[k] for k in ("min_judge_width", "view", "state_model")}
        print(f"{cam.name[:24]:26s} gate={prof['min_judge_width']:3d} view={prof['view']:5s} "
              f"model={prof['state_model']:6s} grade={prof['grade']} p90w={prof['width_p90']}", flush=True)
    if not a.dry:
        merged["_note"] = "auto_profile.py 로 자동 생성·병합. 카메라별 게이트/시점/모델."
        PROFILE.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        print("profile updated:", PROFILE)
    (ROOT / "results" / "auto_profile_last.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
