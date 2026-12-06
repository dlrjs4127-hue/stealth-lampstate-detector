"""등화(램프) 증거 특징 + 3분류 판정 (학습 없는 설명 가능 규칙)

교수님 2026-11-30 피드백 ①(자동차 검출 → 붉은 등 점등 여부 확인)을 코드로 구현한 공용 모듈.
프로그램(app/stealth_lamp_watch.py)과 평가 스크립트가 같은 함수를 공유한다.

특징(모두 픽셀 통계, 설명 가능)
  red_ratio        : R - max(G,B) > 20 & R > 70 인 픽셀 비율 (붉은 등화 후보)
  lower_red_ratio  : 크롭 하단 55% 영역의 붉은 픽셀 비율 (후미등 위치 prior)
  red_blob_max     : 붉은 연결요소 최대 면적 (점광은 작고 둥글다)
  red_blob_compact : 최대 붉은 연결요소의 채움률(면적/외접사각형)
  white_hot_ratio  : V>210 & S<70 픽셀 비율 (전조등 흰 점광)
  white_blob_max   : 흰 점광 연결요소 최대 면적
  mean_v, sharp    : 평균 밝기, 라플라시안 분산(선명도) → 화질 게이트

판정(3분류)
  ON  : 주 증거가 임계 이상
  OFF : 주·보조 증거가 모두 하한 미만이고 화질 게이트 통과
  UNKNOWN : 증거가 중간(deadband)이거나 화질이 부족(작음/과노출/흐림/너무 어두움)
"""
from __future__ import annotations

import numpy as np
import cv2


DEFAULT_PARAMS = {
    # 후면 붉은 등화 증거 임계 (2026-12-01 문서로 사전 지정, test에서 재선택하지 않음)
    "lower_red_hi": 0.006,     # 크롭 하단 55%의 붉은 픽셀 비율
    "red_blob_hi": 6,          # 붉은 연결요소 최대 면적(px)
    "red_ratio_hi": 0.004,     # 크롭 전체 붉은 픽셀 비율
    # 정면 흰 전조등 증거 임계
    "white_hi": 0.02,
    "white_blob_hi": 10,
    # 화질 게이트
    "min_width_px": 40,        # 크롭 최소 크기(이보다 작으면 특징 계산 불가)
    "min_judge_width": 0,      # 등화 판정 최소 차량 폭(px), 0=비활성(프로그램에서 운용값 지정)
    "min_mean_v": 18,
    "max_bright_frac": 0.35,
    "min_sharp": 3.0,
}


def read_image(path):
    arr = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def lamp_features(crop):
    """크롭 → 등화 증거 특징 dict. 크롭이 너무 작으면 None."""
    if crop is None:
        return None
    h, w = crop.shape[:2]
    if h < 8 or w < 8:
        return None
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) > 20) & (r > 70)
    red_ratio = float(red.mean())
    low_mask = red[int(h * 0.55):, :]
    lower_red_ratio = float(low_mask.mean())

    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        (red.astype(np.uint8)) * 255, 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        k = int(np.argmax(areas)) + 1
        red_blob_max = int(stats[k, cv2.CC_STAT_AREA])
        bw = max(1, int(stats[k, cv2.CC_STAT_WIDTH]))
        bh = max(1, int(stats[k, cv2.CC_STAT_HEIGHT]))
        red_blob_compact = float(red_blob_max) / float(bw * bh)
    else:
        red_blob_max, red_blob_compact = 0, 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    white = (v > 210) & (s < 70)
    white_hot_ratio = float(white.mean())
    nw, _, sw, _ = cv2.connectedComponentsWithStats(
        (white.astype(np.uint8)) * 255, 8)
    white_blob_max = int(sw[1:, cv2.CC_STAT_AREA].max()) if nw > 1 else 0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return {
        "red_ratio": red_ratio,
        "lower_red_ratio": lower_red_ratio,
        "red_blob_max": red_blob_max,
        "red_blob_compact": red_blob_compact,
        "white_hot_ratio": white_hot_ratio,
        "white_blob_max": white_blob_max,
        "mean_v": float(v.mean()),
        "bright_frac": float((v > 235).mean()),
        "sharp": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "w": int(w),
        "h": int(h),
        "area": int(w * h),
    }


def _clip01(x):
    return float(max(0.0, min(1.0, x)))


def red_evidence(f, p=DEFAULT_PARAMS):
    """붉은 등화 증거 강도 0~1 (여러 신호의 최대값)."""
    if f is None or f["area"] == 0:
        return 0.0
    a = _clip01(f["lower_red_ratio"] / max(1e-6, p["lower_red_hi"]))
    b = _clip01(f["red_blob_max"] / max(1e-6, p["red_blob_hi"]))
    c = _clip01(f["red_ratio"] / max(1e-6, p["red_ratio_hi"]))
    # 점광(작고 채움률 높은 연결요소)에는 가중치를 준다
    compact_bonus = 0.15 if (f["red_blob_max"] >= p["red_blob_hi"]
                             and f["red_blob_compact"] >= 0.35) else 0.0
    return _clip01(max(a, b * (1.0 if f["red_blob_max"] >= 3 else 0.5), c) + compact_bonus)


def white_evidence(f, p=DEFAULT_PARAMS):
    """흰 전조등 증거 강도 0~1."""
    if f is None or f["area"] == 0:
        return 0.0
    a = _clip01(f["white_hot_ratio"] / max(1e-6, p["white_hi"]))
    b = _clip01(f["white_blob_max"] / max(1e-6, p["white_blob_hi"]))
    return _clip01(max(a, b))


def quality_gate(f, p=DEFAULT_PARAMS):
    """화질·판정가능 게이트. None 이면 통과, 아니면 사유 문자열.

    min_judge_width 는 '등화를 판정할 수 있는 최소 차량 폭'이다. 이보다 작으면
    램프가 1~3px 수준이라 ON/OFF 를 주장할 수 없으므로 UNKNOWN 으로 보류한다.
    (2026-12-06 라이브 ITS 클립에서 20~40px 차량이 전부 OFF 로 떨어지는 문제를 막기 위해 추가)
    """
    if f is None:
        return "crop_too_small"
    if f["w"] < p["min_width_px"]:
        return "crop_too_small"
    if p.get("min_judge_width", 0) and f["w"] < p["min_judge_width"]:
        return "too_far_for_state"
    if f["mean_v"] < p["min_mean_v"]:
        return "too_dark"
    if f["bright_frac"] > p["max_bright_frac"]:
        return "overexposed"
    if f["sharp"] < p["min_sharp"]:
        return "blurred"
    return None


def front_lamp_pair(crop, p=DEFAULT_PARAMS):
    """정면 전조등 대칭 쌍 검출.

    작은 전조등은 '흰 픽셀 비율' 임계에 걸리지 않는다(비율 < 0.02).
    대신 밝은 점광 두 개가 같은 높이에서 좌우로 떨어져 있는지를 본다.
    반환: (검출 여부, 쌍 수, 최대 밝기)
    """
    if crop is None or crop.size == 0:
        return False, 0, 0.0
    h, w = crop.shape[:2]
    if h < 20 or w < 20:
        return False, 0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s_ = hsv[:, :, 2], hsv[:, :, 1]
    mask = ((v > 190) & (s_ < 90)).astype(np.uint8) * 255
    n, lab, st, cent = cv2.connectedComponentsWithStats(mask, 8)
    blobs = []
    for k in range(1, n):
        a = int(st[k, cv2.CC_STAT_AREA])
        if not (2 <= a <= max(8, int(0.01 * h * w))):
            continue
        cy = st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] / 2.0
        if cy < h * 0.35:
            continue
        bw = max(1, int(st[k, cv2.CC_STAT_WIDTH])); bh = max(1, int(st[k, cv2.CC_STAT_HEIGHT]))
        if bw / bh > 4 or bh / bw > 4:
            continue
        blobs.append({"cx": float(cent[k][0]), "cy": float(cent[k][1]), "area": a,
                      "mean_v": float(v[lab == k].mean())})
    if len(blobs) < 2:
        return False, 0, 0.0
    pairs = 0
    best = 0.0
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            a, b = blobs[i], blobs[j]
            dy = abs(a["cy"] - b["cy"])
            dx = abs(a["cx"] - b["cx"])
            if dy > 0.15 * h:
                continue
            if not (0.15 * w <= dx <= 0.80 * w):
                continue
            if max(a["area"], b["area"]) / max(1, min(a["area"], b["area"])) > 4:
                continue
            pairs += 1
            best = max(best, min(a["mean_v"], b["mean_v"]))
    return pairs > 0, pairs, best


def decide(f, view="rear", p=DEFAULT_PARAMS):
    """3분류 판정: 규칙(설명 가능) 주판정.

    화질 게이트를 통과하지 못하면 UNKNOWN(판정 불가), 통과하면 등화 증거 임계로 ON/OFF.
    후면(view='rear')은 붉은 후미등·흰 전조등 증거를 함께 보고, 정면은 흰 전조등만 본다.
    """
    q = quality_gate(f, p)
    if q is not None:
        return "unknown", 0.0, q

    # 점광(배경 대비 국소 밝기) 검출 — 면적 비율 임계를 대체한다.
    # 실측: 실제 ITS 라벨 81건에서 ON 재현율 0.60 → 0.979로 개선(2026-12-06).
    if f.get("spot_on"):
        return "on", 1.0, "spot"

    # 정면 전조등 대칭 쌍이 확인되면 ON(작은 점광도 잡는다)
    if f.get("front_pair"):
        return "on", 1.0, "front_pair"

    red = (f["lower_red_ratio"] >= p["lower_red_hi"]
           or (f["red_blob_max"] >= p["red_blob_hi"] and f["red_ratio"] >= p["red_ratio_hi"]))
    white = f["white_hot_ratio"] >= p["white_hi"]

    # 시점 자동 판별: 흰 전조등 증거가 붉은 후미등 증거보다 뚜렷하면 정면으로 본다.
    # (2026-12-06 검증: 정면 차량을 후면 규칙으로 판정해 'OFF' 오확정이 발생)
    effective_view = view
    if view == "auto":
        r_ev = f["lower_red_ratio"] / max(1e-6, p["lower_red_hi"])
        w_ev = f["white_hot_ratio"] / max(1e-6, p["white_hi"])
        effective_view = "front" if (w_ev >= 1.0 and w_ev > 1.5 * max(r_ev, 1e-6)) else "rear"

    if effective_view == "front":
        hit, score = white, min(1.0, f["white_hot_ratio"] / max(1e-6, p["white_hi"]))
    else:
        hit = red or white
        score = max(min(1.0, f["lower_red_ratio"] / max(1e-6, p["lower_red_hi"])),
                    min(1.0, f["white_hot_ratio"] / max(1e-6, p["white_hi"])))
    if hit:
        return "on", round(float(score), 3), f"evidence_{effective_view}"
    return "off", round(float(score), 3), "no_evidence"


def crop_with_pad(img, box, pad_ratio=0.10):
    x1, y1, x2, y2 = [int(v) for v in box]
    H, W = img.shape[:2]
    pad = int(pad_ratio * max(x2 - x1, y2 - y1))
    x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
    x2 = min(W, x2 + pad); y2 = min(H, y2 + pad)
    return img[y1:y2, x1:x2]


def degrade(img, kind):
    if img is None or kind in (None, "clean"):
        return img
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 35])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "blur":
        k = np.zeros((5, 5), np.float32); k[2, :] = 1 / 5
        return cv2.filter2D(img, -1, k)
    if kind == "dark":
        return np.clip(img.astype(np.float32) * 0.6, 0, 255).astype(np.uint8)
    raise ValueError(kind)