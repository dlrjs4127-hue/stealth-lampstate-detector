"""ITS 카메라 적합성 진단 (observability grading)

질문: "이 카메라로 야간 등화 상태를 판정할 수 있는가?" 에 등급으로 답한다.

등급 기준(2026-12-06 실측 기반)
  A  표본 20대 이상 + 판정가능(폭≥60px) 비율 ≥25% + 화질 양호  → 등화 모니터링 후보
  B  판정가능 비율 ≥10% (또는 표본 부족)                      → 조건부(근접 차로만)
  C  그 미만                                                  → 등화 통계 불가, 감시용

출력 지표
  vehicles, vehicles_per_frame, width_p50/p90, judgeable_ratio,
  overexposed_ratio, blur_ratio, rear_evidence_ratio, grade
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import lamp_features as L

MIN_JUDGE_WIDTH = 60


def _frame_quality(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {"sharp": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "bright_frac": float((g > 235).mean())}


def grade_advice(g):
    return {
        "A": "등화 상태 모니터링 후보. 관측 게이트(60px)로 후보 선별 가능.",
        "B": "조건부. 근접 차로·대형 차량만 판정 가능. 통계 산출에는 부적합.",
        "C": "판정 불가. 검출·교통량 감시용으로만 사용하고 등화 통계는 내지 말 것.",
    }.get(g, "")


def analyze(frames, detector, min_width=MIN_JUDGE_WIDTH, conf=0.30):
    widths, qualities = [], []
    red_ev, white_ev = [], []
    n_frames = 0
    for p in frames:
        img = L.read_image(p)
        if img is None:
            continue
        n_frames += 1
        qualities.append(_frame_quality(img))
        for d in detector(img):
            if d["score"] < conf:
                continue
            x1, y1, x2, y2 = d["box"]
            widths.append(x2 - x1)
            f = L.lamp_features(L.crop_with_pad(img, d["box"]))
            if f is None:
                continue
            red_ev.append(f["lower_red_ratio"])
            white_ev.append(f["white_hot_ratio"])

    widths = np.array(widths) if widths else np.zeros(0)
    judgeable = float((widths >= min_width).mean()) if len(widths) else 0.0
    over = float(np.mean([q["bright_frac"] > 0.35 for q in qualities])) if qualities else 0.0
    blur = float(np.mean([q["sharp"] < 3.0 for q in qualities])) if qualities else 0.0

    if len(widths) == 0:
        grade = "C"
    elif len(widths) < 20:
        grade = "B" if judgeable >= 0.10 else "C"
    elif judgeable >= 0.25 and over <= 0.20 and blur <= 0.20:
        grade = "A"
    elif judgeable >= 0.10:
        grade = "B"
    else:
        grade = "C"

    rear_ratio = 0.0
    if red_ev and white_ev:
        r = np.array(red_ev); w = np.array(white_ev)
        rear_ratio = float((r > w).mean())

    return {
        "frames": n_frames,
        "vehicles": int(len(widths)),
        "vehicles_per_frame": round(len(widths) / max(1, n_frames), 2),
        "width_p50": round(float(np.percentile(widths, 50)), 1) if len(widths) else 0.0,
        "width_p90": round(float(np.percentile(widths, 90)), 1) if len(widths) else 0.0,
        "judgeable_ratio": round(judgeable, 3),
        "overexposed_ratio": round(over, 3),
        "blur_ratio": round(blur, 3),
        "rear_evidence_ratio": round(rear_ratio, 3),
        "grade": grade,
        "min_judge_width": min_width,
    }


def analyze_cameras(set_dir, detector, min_width=MIN_JUDGE_WIDTH):
    """수집 세트(카메라별 하위 폴더)를 카메라 단위로 진단한다."""
    out = []
    for cam in sorted(Path(set_dir).iterdir()):
        if not cam.is_dir():
            continue
        frames = sorted([p for p in cam.rglob("*") if p.suffix.lower() in (".png", ".jpg")])
        if not frames:
            continue
        r = analyze(frames, detector, min_width=min_width)
        r["camera"] = cam.name
        r["advice"] = grade_advice(r["grade"])
        out.append(r)
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
    from stealth_lamp_watch import OnnxDetector
    det = OnnxDetector(Path(__file__).resolve().parent.parent / "models"
                       / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    target = Path(sys.argv[1])
    if any(target.glob("frame_*")):
        print(json.dumps(analyze(sorted(target.rglob("frame_*")), det), ensure_ascii=False, indent=2))
    else:
        for r in analyze_cameras(target, det):
            print(json.dumps(r, ensure_ascii=False))
