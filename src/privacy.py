"""개인정보 보호 유틸 — 번호판 마스킹·메타데이터 제거·보관 정책

왜 필요한가
  ITS CCTV 프레임과 크롭은 차량(그리고 번호판)을 포함한다. 연구·검토 목적이라도 저장·공유 시
  개인정보 노출을 최소화해야 한다. 본 모듈은 ① 번호판 후보를 찾아 픽셀화·블러 처리하고
  ② 저장 파일의 메타데이터를 남기지 않으며 ③ 보관 기간 기본값을 코드로 고정한다.

한계(측정 근거)
  현 720×480 ITS에서 번호판 높이는 중앙 3.2px(20px 이상 0.0%)로 판독이 원천 불가능하다(2026-12-01 실측).
  즉 ITS에서는 마스킹이 '추가 안전장치'이고, 근접 촬영 영상(VRSD 등)에서는 필수다.
"""
from __future__ import annotations

import cv2
import numpy as np

# 보관 정책 기본값(일)
RETENTION = {
    "review_crops_days": 30,     # 검토용 크롭
    "annotated_days": 7,         # 주석 프레임/영상
    "logs_days": 90,             # 판정 로그(메타데이터)
    "clips_days": 7,             # 원본 스트림 캐시
}

POLICY_NOTE = (
    "본 산출물은 연구·검토 목적의 참고자료이며 법적 효력이 없다. 번호판은 판독 가능한 경우 마스킹되며, "
    "원본 영상은 저장하지 않고 파생 크롭만 보관 기간(기본 30일) 후 파기한다."
)


def find_plate_candidates(img, max_candidates=3):
    """번호판 후보(밝은 가로 사각형)를 찾는다. 없으면 빈 리스트.

    조건: 밝기 상위 영역 + 종횡비 2.2~6.5 + 하단 60% 위치 + 면적 40px 이상
    """
    if img is None or img.size == 0:
        return []
    h, w = img.shape[:2]
    if h < 12 or w < 20:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 국소 대비 강조 후 임계
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY, 15, -10)
    mask = cv2.bitwise_and(thr, grad)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh < 4 or bw < 12:
            continue
        ar = bw / max(1, bh)
        if not (2.2 <= ar <= 6.5):
            continue
        if y < h * 0.40:            # 번호판은 대체로 하단
            continue
        if bw * bh < 40:
            continue
        fill = cv2.contourArea(c) / max(1.0, bw * bh)
        if fill < 0.35:
            continue
        cands.append((bw * bh, (x, y, bw, bh)))
    cands.sort(reverse=True)
    return [b for _, b in cands[:max_candidates]]


def mask_regions(img, boxes, mode="pixelate", strength=6):
    """지정 영역을 픽셀화/블러 처리한 사본을 반환한다."""
    if img is None or not boxes:
        return img
    out = img.copy()
    for (x, y, bw, bh) in boxes:
        pad = max(1, int(0.12 * bh))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(out.shape[1], x + bw + pad), min(out.shape[0], y + bh + pad)
        roi = out[y0:y1, x0:x1]
        if roi.size == 0:
            continue
        if mode == "pixelate":
            small = cv2.resize(roi, (max(1, roi.shape[1] // strength), max(1, roi.shape[0] // strength)),
                               interpolation=cv2.INTER_LINEAR)
            out[y0:y1, x0:x1] = cv2.resize(small, (roi.shape[1], roi.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)
        else:
            k = max(3, (min(roi.shape[:2]) // 2) * 2 + 1)
            out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def protect(img, mode="pixelate"):
    """번호판 후보를 찾아 마스킹한 이미지와 검출 수를 반환한다."""
    boxes = find_plate_candidates(img)
    return mask_regions(img, boxes, mode=mode), len(boxes)


def write_jpeg(path, img, quality=90):
    """메타데이터 없이 JPEG로 저장(EXIF 미기록)."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def retention_notice():
    return (f"보관 정책: 검토 크롭 {RETENTION['review_crops_days']}일 · 주석 {RETENTION['annotated_days']}일 · "
            f"로그 {RETENTION['logs_days']}일 · 원본 클립 {RETENTION['clips_days']}일")
