"""시간축 누적(C) 검증 — 트랙 상태 뒤집힘 감소 측정 (E34)

아이디어: 같은 차량(트랙)의 프레임별 판정을 3프레임 중앙값으로 평활하면
         상태 뒤집힘(flip)이 줄어드는가?

절차
  1) 라이브 클립(3fps) 88프레임에서 검출 + IoU 트래킹
  2) 트랙별 상태 시퀀스(raw) 수집
  3) 3프레임 중앙값 필터 적용 시퀀스(smooth) 생성
  4) 지표: 트랙당 flip 횟수, ON↔OFF 전환 비율, UNKNOWN 비율
출력: results/temporal_flip.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from stealth_lamp_watch import OnnxDetector, IoUTracker

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
FRAMES = Path(r"D:\Cache\its_video\vrsd_seq")


def main():
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    tracker = IoUTracker(iou_th=0.25, max_age=4)
    seqs = {}
    for idx, p in enumerate(sorted(list(FRAMES.glob("*.png")) + list(FRAMES.glob("*.jpg")))[:300]):
        img = L.read_image(p)
        if img is None:
            continue
        rows = []
        for d in det(img):
            f = L.lamp_features(L.crop_with_pad(img, d["box"]))
            if f is None:
                continue
            fp, _, _ = L.front_lamp_pair(L.crop_with_pad(img, d["box"]))
            f["front_pair"] = fp
            st, score, why = L.decide(f, view="auto")
            rows.append({"box": d["box"], "state": st})
        for d in tracker.update(rows):
            seqs.setdefault(d["track_id"], []).append(d["state"])

    def flips(seq):
        vals = [s for s in seq if s in ("on", "off")]
        return sum(1 for a, b in zip(vals, vals[1:]) if a != b), len(vals)

    def smooth(seq, k=3):
        out = []
        for i in range(len(seq)):
            w = seq[max(0, i - k // 2): i + k // 2 + 1]
            vals = [s for s in w if s in ("on", "off")]
            if not vals:
                out.append("unknown"); continue
            out.append("on" if vals.count("on") >= vals.count("off") else "off")
        return out

    raw_f = raw_n = sm_f = sm_n = 0
    per_track = []
    for tid, seq in seqs.items():
        if len(seq) < 3:
            continue
        f1, n1 = flips(seq)
        f2, n2 = flips(smooth(seq))
        raw_f += f1; raw_n += n1; sm_f += f2; sm_n += n2
        per_track.append({"track": tid, "len": len(seq), "raw_flips": f1, "smooth_flips": f2})

    out = {
        "tracks": len(per_track),
        "decisions_raw": raw_n,
        "decisions_smoothed": sm_n,
        "raw_flips": raw_f,
        "smoothed_flips": sm_f,
        "raw_flip_rate": round(raw_f / max(1, raw_n), 4),
        "smoothed_flip_rate": round(sm_f / max(1, sm_n), 4),
        "flip_reduction_pct": round(100 * (1 - sm_f / max(1, raw_f)), 1) if raw_f else 0.0,
        "example_tracks": per_track[:5],
    }
    RES.joinpath("temporal_flip.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
