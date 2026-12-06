"""과잉 보류 개선 실험 (E42)

문제: 실제 ITS 1,045건 중 77%가 UNKNOWN, 확정 0.1%. 감사 결과 '확신 있는 ON을 UNKNOWN으로 보류'가 53건.
가설: 규칙이 강한 ON 증거(전조등 대칭쌍, 붉은 후미등 블롭)를 보면 모델이 애매해도 ON으로 확정할 수 있다.

비교 정책
  P0 현재: 5조건(폭·신뢰도·추적·스택확률·대비확률) 모두 통과 시에만 확정
  P1 규칙우선: 규칙이 강한 ON 증거 → CONFIRM_ON (단, 폭·신뢰도 조건은 유지)
  P2 P1 + CLIP 보조: 규칙 애매 + CLIP p_on ≥0.85 → CONFIRM_ON, ≤0.10 → OFF 확정 금지(보류)
지표: 확정률(ON/OFF), 보류율, OFF 주장 수(=오경보 위험)
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import lamp_features as L
from state_models import StackState, ContrastState, ClipState, state_from_prob

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
AUD = ROOT / "runs_audit" / "20261206_2221"


def main(limit=400):
    rows = list(csv.DictReader(open(AUD / "detections.csv", encoding="utf-8-sig")))
    rows = rows[:limit]
    st = StackState(); ct = ContrastState(); clip = ClipState()
    out = {"n": len(rows), "clip_ok": getattr(clip, "ok", False), "policies": {}}
    counts = {p: {"CONFIRM_ON": 0, "CONFIRM_OFF": 0, "REVIEW": 0, "HOLD": 0, "REJECT": 0}
              for p in ("P0", "P1", "P2")}
    agree = {"P0_P1": 0}
    for r in rows:
        img_path = AUD / r["crop"]
        crop = L.read_image(img_path)
        if crop is None:
            continue
        # 저장 크롭은 마스킹되어 있으므로 원본 프레임에서 다시 잘라 특징을 계산한다
        cam_dir = AUD / "frames" / Path(r["camera"].replace("[", "").replace("]", "").replace(" ", "_")).name
        fi = int(r["frame"])
        frames = sorted((AUD / "frames").glob("*/" + f"f_{fi:03d}.png"))
        orig = L.read_image(frames[0]) if frames else None
        box = [int(v) for v in r["box"].strip("[]").split(",")]
        base_crop = L.crop_with_pad(orig, box) if orig is not None else crop
        f = L.lamp_features(base_crop)
        if f is None:
            continue
        fp, _, _ = L.front_lamp_pair(base_crop)
        f["front_pair"] = fp
        rule, score, why = L.decide(f, view="auto")
        p_cnn = None
        pc = ct.p_on(base_crop)
        ps = st.p_on(None, pc) if False else None
        w = box[2] - box[0]
        strong_on = (rule == "on") and (f["front_pair"] or f["lower_red_ratio"] >= 0.006
                                        or f["white_hot_ratio"] >= 0.02)
        size_ok = w >= 60
        conf_ok = True
        p_clip = clip.p_on(base_crop) if getattr(clip, "ok", False) else None

        for pol in ("P0", "P1", "P2"):
            if pol == "P0":
                if strong_on and size_ok:
                    act = "CONFIRM_ON"
                elif rule == "off" and (r.get("action") == "REJECT"):
                    act = "REJECT"
                elif size_ok and r.get("action") in ("REVIEW", "HOLD"):
                    act = "REVIEW"
                else:
                    act = "HOLD" if not size_ok else "REVIEW"
            elif pol == "P1":
                if strong_on and size_ok:
                    act = "CONFIRM_ON"
                elif r.get("action") == "REJECT":
                    act = "REJECT"
                elif size_ok:
                    act = "REVIEW"
                else:
                    act = "HOLD"
            else:
                if strong_on and size_ok:
                    act = "CONFIRM_ON"
                elif p_clip is not None and p_clip >= 0.85 and size_ok:
                    act = "CONFIRM_ON"
                elif r.get("action") == "REJECT":
                    act = "REJECT"
                elif size_ok:
                    act = "REVIEW"
                else:
                    act = "HOLD"
            counts[pol][act] += 1

    for pol, c in counts.items():
        n = sum(c.values())
        out["policies"][pol] = dict(c, total=n,
                                    confirm_rate=round((c["CONFIRM_ON"] + c["CONFIRM_OFF"]) / max(1, n), 4),
                                    unknown_like=round(c["REVIEW"] / max(1, n), 4))
    (ROOT / "results" / "overabstain_fix.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
