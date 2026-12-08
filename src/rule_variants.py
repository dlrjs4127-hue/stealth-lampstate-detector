"""판정 규칙 변형 비교 (E85)

질문: 밝기 정규화·위치 고정·시점별 색·전처리 감마 중 무엇이 실제로 도움이 되나.
측정 세 가지
  1) 점등 근거율: 야간 실측 차량에서 '근거 있음' 비율 (높을수록 재현)
  2) 철회율: 램프 픽셀만 지웠을 때 판정이 OFF로 뒤집히는 비율 (높을수록 특이)
  3) 오발률: 차량이 없는 빈 노면·표지 패치에서 '근거 있음'이 나오는 비율 (낮을수록 좋음)

사용
  python src/rule_variants.py --run runs_anomaly/20261208_2200
산출물
  results/rule_variants.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"


def read(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)


def crop(img, box):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    return img[y1:y2, x1:x2]


def stats(c):
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    return b, g, r, v, sat


# ---------- 변형 ----------
def v1_band(c, view=None):
    """현행: 하단 45% 밴드 전체에서 포화 색광원/적색 3px."""
    b, g, r, v, sat = stats(c)
    h = c.shape[0]
    band = slice(int(h * 0.45), h)
    lamp = ((v >= 190) & (sat >= 40)) | (v >= 235)
    red = (r >= 175) & ((r - np.maximum(g, b)) >= 40)
    return int(lamp[band].sum()) >= 3 or int(red[band].sum()) >= 3


def v2_zone(c, view=None):
    """위치 고정: 하단 밴드의 좌/우 코너 존에서 각각 2px 이상(좌우 대칭 요구)."""
    b, g, r, v, sat = stats(c)
    h, w = c.shape[:2]
    y0 = int(h * 0.55)
    zy = slice(y0, h)
    lx = slice(0, max(3, int(w * 0.32)))
    rx = slice(max(0, w - max(3, int(w * 0.32))), w)
    lamp = ((v >= 190) & (sat >= 40)) | (v >= 235)
    red = (r >= 175) & ((r - np.maximum(g, b)) >= 40)
    ev = lamp | red
    left = int(ev[zy, lx].sum())
    right = int(ev[zy, rx].sum())
    return left >= 2 and right >= 2


def v3_view(c, view=None):
    """시점별 색: 후방 시점이면 적색(후미등), 전방이면 백색 포화(전조등)."""
    b, g, r, v, sat = stats(c)
    h = c.shape[0]
    band = slice(int(h * 0.45), h)
    if view == "rear":
        red = (r >= 175) & ((r - np.maximum(g, b)) >= 40)
        return int(red[band].sum()) >= 2
    white = ((v >= 200) & (sat <= 60)) | (v >= 240)
    return int(white[band].sum()) >= 3


def v4_norm(c, view=None):
    """프레임 밝기 정규화 후 현행 규칙(주변 도로 밝기에 강건하게)."""
    return v1_band(normalize(c), view)


def normalize(c):
    v = c.max(axis=2).astype(np.float32)
    med = float(np.median(v))
    if med <= 1:
        return c
    gain = 110.0 / med
    out = np.clip(c.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out


def v5_gamma(c, view=None):
    """감마 0.7 전처리 후 현행 규칙(어두운 램프를 끌어올림)."""
    lut = np.array([((i / 255.0) ** 0.7) * 255 for i in range(256)], np.uint8)
    return v1_band(cv2.LUT(c, lut), view)


def v6_pair(c, view=None):
    """좌우 코너 중 한쪽 2px 이상 + 좌우 합계 3px 이상(대칭은 완화)."""
    b, g, r, v, sat = stats(c)
    h, w = c.shape[:2]
    zy = slice(int(h * 0.55), h)
    lx = slice(0, max(3, int(w * 0.32)))
    rx = slice(max(0, w - max(3, int(w * 0.32))), w)
    ev = (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))
    left, right = int(ev[zy, lx].sum()), int(ev[zy, rx].sum())
    return (left >= 2 or right >= 2) and (left + right) >= 3


def v7_small(c, view=None):
    """광원 덩어리 크기 제한: 근거 픽셀의 외곽 높이가 상자 높이의 35% 이하."""
    b, g, r, v, sat = stats(c)
    h, w = c.shape[:2]
    zy = slice(int(h * 0.5), h)
    ev = (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))
    m = ev[zy].astype(np.uint8)
    if m.sum() < 3:
        return False
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 2 and st[i, cv2.CC_STAT_HEIGHT] <= max(3, int(h * 0.35)):
            return True
    return False


def v8_twopair(c, view=None):
    """좌우에 각각 1px 이상 + 서로 다른 덩어리(램프는 좌우 한 쌍)."""
    b, g, r, v, sat = stats(c)
    h, w = c.shape[:2]
    zy = slice(int(h * 0.55), h)
    lx = slice(0, max(3, int(w * 0.35)))
    rx = slice(max(0, w - max(3, int(w * 0.35))), w)
    ev = (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))
    left, right = int(ev[zy, lx].sum()), int(ev[zy, rx].sum())
    return left >= 1 and right >= 1 and (left + right) >= 3


def v9_edge(c, view=None):
    """현행에서 중앙 40% 폭을 제외(램프는 좌우 끝, 노면 반사는 중앙)."""
    b, g, r, v, sat = stats(c)
    h, w = c.shape[:2]
    zy = slice(int(h * 0.45), h)
    ev = (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))
    c0, c1 = int(w * 0.30), max(int(w * 0.30) + 1, int(w * 0.70))
    left = int(ev[zy, :c0].sum())
    right = int(ev[zy, c1:].sum())
    return (left + right) >= 3


def v10_cluster(c, view=None):
    """현행 + 덩어리 2개 이상(좌우 램프) + 각 덩어리 면적 2px 이상."""
    b, g, r, v, sat = stats(c)
    h, w = c.shape[:2]
    zy = slice(int(h * 0.45), h)
    ev = (((v >= 190) & (sat >= 40)) | (v >= 235)) | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))
    m = ev[zy].astype(np.uint8)
    if m.sum() < 3:
        return False
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    blobs = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 2]
    if len(blobs) < 2:
        return False
    xs = sorted(cen[i][0] for i in blobs)
    return (xs[-1] - xs[0]) >= w * 0.25


def _norm_crop(c):
    v = c.max(axis=2).astype(np.float32)
    hi = float(np.percentile(v, 99))
    if hi < 30:
        return c
    return np.clip(c.astype(np.float32) * (235.0 / hi), 0, 255).astype(np.uint8)


def v11_p99(c, view=None):
    """차량 상자 자체를 99백분위로 정규화한 뒤 현행 규칙(노출 차이 보정)."""
    return v1_band(_norm_crop(c), view)


def v12_band35(c, view=None):
    """밴드를 상자 하단 65%(=상위 35%부터)로 넓힌다(램프가 중간 높이에 있음)."""
    b, g, r, v, sat = stats(c)
    h = c.shape[0]
    band = slice(int(h * 0.35), h)
    lamp = ((v >= 190) & (sat >= 40)) | (v >= 235)
    red = (r >= 175) & ((r - np.maximum(g, b)) >= 40)
    return int(lamp[band].sum()) >= 3 or int(red[band].sum()) >= 3


VARIANTS = {"v1_band": v1_band, "v2_zone": v2_zone, "v3_view": v3_view,
            "v4_norm": v4_norm, "v5_gamma": v5_gamma,
            "v6_pair": v6_pair, "v7_small": v7_small, "v8_twopair": v8_twopair,
            "v9_edge": v9_edge, "v10_cluster": v10_cluster,
            "v11_p99": v11_p99, "v12_band35": v12_band35}


def lamp_mask(c):
    bgr = c.astype(np.int16)
    v = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    m = (((v >= 175) & ((v - mn) >= 35)) | (v >= 225)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_anomaly/20261208_2200")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--neg", type=int, default=120)
    ap.add_argument("--removal", type=int, default=24)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()

    run = ROOT / a.run
    items = json.loads((ROOT / "runs_anomaly" / "_audit" / "census_items.json").read_text(encoding="utf-8"))
    profiles = json.loads((ROOT / "configs" / "camera_profiles.json").read_text(encoding="utf-8"))
    rng = random.Random(a.seed)

    pos, negs = [], []
    cams = sorted(p for p in (run / "frames").iterdir() if p.is_dir())
    for cam_dir in cams:
        name = [k for k in profiles if k.strip("_") and cam_dir.name.strip("_").endswith(k.split("]")[-1].strip()[:2])]
        view = None
        for k, v in profiles.items():
            if isinstance(v, dict) and v.get("view") and (k.split("]")[-1].strip()[:3] in cam_dir.name):
                view = v["view"]
                break
        boxes = [i["box"] for i in items if i["cam"] == cam_dir.name]
        names = sorted({i["file"] for i in items if i["cam"] == cam_dir.name})
        frames = [cam_dir / n for n in names if (cam_dir / n).exists()][:8]
        for f in frames:
            img = read(f)
            if img is None:
                continue
            fb = [i for i in items if i["cam"] == cam_dir.name and i["file"] == f.name]
            for it in fb:
                c = crop(img, it["box"])
                if c is not None:
                    pos.append((c, view))
            # 음성: 차량 없는 같은 크기 패치
            for _ in range(a.neg // max(1, len(cams) * 6)):
                if not boxes:
                    break
                ref = rng.choice(boxes)
                w, h = ref[2] - ref[0], ref[3] - ref[1]
                x = rng.randint(0, max(0, img.shape[1] - w - 1))
                y = int(img.shape[0] * 0.55) + rng.randint(0, max(0, int(img.shape[0] * 0.4) - h - 1))
                cand = [x, y, x + w, y + h]
                if any(iou(cand, b) > 0.1 for b in boxes):
                    continue
                c = crop(img, cand)
                if c is not None:
                    negs.append((c, view))

    # 램프 제거 표본
    removal = []
    for c, view in pos[: a.removal]:
        m = lamp_mask(c)
        if m.sum() == 0:
            continue
        removal.append((c, cv2.inpaint(c, m, 4, cv2.INPAINT_TELEA), view))

    out = {}
    for name, fn in VARIANTS.items():
        on = sum(1 for c, v in pos if fn(c, v))
        fire_neg = sum(1 for c, v in negs if fn(c, v))
        flip = sum(1 for a0, a1, v in removal if fn(a0, v) and not fn(a1, v))
        out[name] = {
            "pos_n": len(pos), "on_rate": round(on / max(1, len(pos)), 3),
            "neg_n": len(negs), "neg_fire_rate": round(fire_neg / max(1, len(negs)), 3),
            "removal_n": len(removal), "flip_rate": round(flip / max(1, len(removal)), 3),
        }
        print(name, out[name])

    RES.mkdir(exist_ok=True)
    (RES / "rule_variants.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
