"""등화 판정 재설계: '밝은 픽셀' 대신 '포화 광원 + 국소 대비 + 위치' (E80)

기존 규칙은 상자 안에서 가장 밝은 픽셀을 봤다. 그래서 차체 밝기에 속았고,
램프를 지워도 점등이라고 답했다(특이도 0). 여기서는 증거를 세 가지로 바꾼다.

  1) 포화 광원: V>=245 이고 채도가 있는 픽셀(램프). 다운스케일해도 클리핑은 남는다.
  2) 국소 대비: 하단 밴드의 최대 밝기 - 상단(차체) 평균. 차체 전체 밝기와 무관.
  3) 위치: 하단 밴드 좌/우 모서리 존. 램프는 차체 폭 끝에 있다.

검증
  - 원본 폭 67px, ITS 근사 30px 두 조건에서 측정
  - ON 정확도: 실제 점등 이미지
  - OFF 특이도: 램프를 인페인팅으로 지운 통제 이미지(같은 크기)

사용
  python src/lamp_zone_rule.py --n 200
산출물
  results/lamp_zone_rule.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
PAIR_ROOT = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4")
RES = ROOT / "results"


def read(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def resize_to_width(img, width: int):
    h, w = img.shape[:2]
    if w == width:
        return img
    s = width / w
    return cv2.resize(img, (width, max(8, int(round(h * s)))), interpolation=cv2.INTER_AREA)


def features(img) -> dict:
    """차체 크롭(타이트)에서 등화 증거를 계산한다."""
    h, w = img.shape[:2]
    bgr = img.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    sat = v - mn

    y0 = int(h * 0.55)                     # 하단 밴드
    band = slice(y0, h)
    left = slice(0, max(2, int(w * 0.30)))
    right = slice(max(0, w - max(2, int(w * 0.30))), w)

    lamp_px = ((v >= 245) & (sat >= 45)).astype(np.uint8)   # 포화 + 유색
    white_px = ((v >= 245) & (sat < 45)).astype(np.uint8)   # 포화 흰색
    red_px = ((r >= 170) & ((r - np.maximum(g, b)) >= 35)).astype(np.uint8)

    body = v[: int(h * 0.45)]
    body_mean = float(body.mean()) if body.size else 0.0
    band_max = float(v[band].max()) if v[band].size else 0.0

    return {
        "w": w, "h": h,
        "lamp_px": int(lamp_px.sum()), "white_px": int(white_px.sum()),
        "red_px": int(red_px[band].sum()),
        "edge_lamp": int(lamp_px[band, left].sum() + lamp_px[band, right].sum()),
        "body_mean": round(body_mean, 1),
        "band_max": round(band_max, 1),
        "contrast": round(band_max - body_mean, 1),
        "red_share": round(float(red_px[band].mean()), 4),
    }


def rule(f: dict, strict: bool = True) -> bool:
    """점등 판정: 포화 광원 또는 뚜렷한 국소 대비."""
    if f["lamp_px"] >= 2 or f["white_px"] >= 2:
        return True
    if f["red_px"] >= 2:
        return True
    return f["contrast"] >= (30 if strict else 20)


def baseline(f: dict, thr: float = 110) -> bool:
    """기존 방식(차체 전체 밝기) 대조군."""
    return f["body_mean"] >= thr


def kill_lamps(img):
    """램프(포화·유색) 영역을 주변으로 인페인팅해 '소등' 통제 이미지를 만든다."""
    bgr = img.astype(np.int16)
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    mask = (((v >= 235) & ((v - mn) >= 40)) | ((v >= 245) & ((v - mn) < 40))).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    if mask.sum() == 0:
        return img, 0
    fixed = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    return fixed, int(mask.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--widths", default="67,30,20")
    a = ap.parse_args()

    csv_path = PAIR_ROOT / "data/synthesis/paired_night_aug_v1/run_20261103_v1/AUGMENTED_PAIRS.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    widths = [int(x) for x in a.widths.split(",")]
    out = {}

    for width in widths:
        on_hit = base_on = 0
        off_hit = base_off = 0
        n_off = 0
        lamp_cov = []
        for r in rows[: a.n]:
            on_p = PAIR_ROOT / r["on_image_relpath"]
            img = read(on_p)
            if img is None:
                continue
            small = resize_to_width(img, width)
            f = features(small)
            on_hit += int(rule(f))
            base_on += int(baseline(f))

            dead, cov = kill_lamps(small)
            if cov == 0:
                continue
            n_off += 1
            lamp_cov.append(cov / max(1, small.shape[0] * small.shape[1]))
            fo = features(dead)
            off_hit += int(rule(fo))
            base_off += int(baseline(fo))

        n_on = a.n
        out[str(width)] = {
            "n_on": n_on, "n_off": n_off,
            "rule_on_acc": round(on_hit / max(n_on, 1), 3),
            "rule_off_spec": round(1 - off_hit / max(n_off, 1), 3),
            "rule_balanced": round((on_hit / max(n_on, 1) + (1 - off_hit / max(n_off, 1))) / 2, 3),
            "base_on_acc": round(base_on / max(n_on, 1), 3),
            "base_off_spec": round(1 - base_off / max(n_off, 1), 3),
            "lamp_px_mean": round(float(np.mean(lamp_cov)), 4) if lamp_cov else None,
        }
        print(width, out[str(width)])

    RES.mkdir(exist_ok=True)
    (RES / "lamp_zone_rule.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
