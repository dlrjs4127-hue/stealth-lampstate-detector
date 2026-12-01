"""교수님 피드백 반영: 학습 없이 '차량 검출 + 붉은 등화(램프) 점등 판정' 규칙 알고리즘

구성
 1) 차량 검출: 사전학습 YOLO(COCO) — 학습 불필요
 2) 램프 상태 판정: 크롭에서 붉은 등화(후미등) 증거 + 흰색 등화(전조등) 증거를 계산하는 규칙
    - red_ratio: R - max(G,B) > 20 & R > 70 픽셀 비율
    - max_red_blob: 연결요소 최대 면적(작은 점광도 잡기)
    - lower_half_ratio: 하단 45% 영역 내 붉은 픽셀 비율(후미등 위치 prior)
    - white_hot: V>210 & S<60 픽셀 비율(전조등)
 3) 판정: 붉은 증거 또는 흰 등화 증거가 임계 이상이면 ON, 아니면 OFF

평가
 - 실제 ON/OFF 대응쌍 628(val 분할)에서 정확도/F1
 - 램프 균형쌍 20쌍(동일 장면, 램프만 차이)에서 정확도  ← 현재 CNN은 ON 0.30
 - 열화(JPEG35, 블러) 조건
 - ITS 프레임에서 파이프라인 속도/검출 수
"""
import csv, json, time
from pathlib import Path
import numpy as np, cv2
import ultralytics.utils as uu, ultralytics.utils.checks as chk
uu.ONLINE = False; chk.check_font = lambda *a, **k: None
from ultralytics import YOLO

PAIR = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4\data\synthesis\paired_night_aug_v1\run_20261103_v1")
BAL = Path(r"D:\Cache\stealth_w4\pairs108\pairs")
ITS = Path(r"D:\Cache\its_night\2026-11-20_2000")
OUT = Path(r"D:\Cache\stealth_w4\rule_lamp")
OUT.mkdir(parents=True, exist_ok=True)

def rd(p): return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)

def lamp_features(crop):
    h, w = crop.shape[:2]
    if h < 8 or w < 8:
        return None
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) > 20) & (r > 70)
    red_ratio = float(red.mean())
    # 하단 영역(후미등 prior)
    low = red[int(h * 0.55):, :]
    lower_ratio = float(low.mean())
    # 최대 붉은 연결요소
    mask = (red.astype(np.uint8)) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    max_blob = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    # 흰 등화
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    white_hot = float(((v > 210) & (s < 70)).mean())
    return {"red_ratio": red_ratio, "lower_ratio": lower_ratio,
            "max_red_blob": max_blob, "white_hot": white_hot,
            "area": h * w}

def decide(f, red_ratio_th=0.004, blob_th=6, lower_th=0.006, white_th=0.02):
    """ON 조건: 하단 붉은 비율 충분 or 큰 붉은 점광(블롭) 또는 전조등 흰 점광"""
    if f is None:
        return "unknown", 0.0
    ev_red = 1.0 if (f["lower_ratio"] >= lower_th or (f["max_red_blob"] >= blob_th and f["red_ratio"] >= red_ratio_th)) else 0.0
    ev_white = 1.0 if f["white_hot"] >= white_th else 0.0
    score = max(ev_red, ev_white)
    return ("on" if score > 0 else "off"), score

def degrade(img, kind):
    if kind == "clean": return img
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 35])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "blur":
        k = np.zeros((5, 5), np.float32); k[2, :] = 1/5
        return cv2.filter2D(img, -1, k)
    return img

def eval_pairs(kind="clean"):
    rows = list(csv.DictReader(open(PAIR / "AUGMENTED_PAIRS.csv", encoding="utf-8-sig")))
    on_ok = off_ok = n = 0
    for i, r in enumerate(rows):
        if i % 7 != 0:      # 기존 CNN 평가와 동일한 val 분할
            continue
        for col, truth in (("on_image_relpath", "on"), ("off_image_relpath", "off")):
            p = PAIR / "images" / Path(r[col]).name
            if not p.exists(): continue
            img = rd(p)
            if img is None: continue
            st, _ = decide(lamp_features(degrade(img, kind)))
            n += 1
            if truth == "on" and st == "on": on_ok += 1
            if truth == "off" and st == "off": off_ok += 1
    on_n = max(1, n // 2)
    return {"n": n, "on_acc": round(on_ok / on_n, 4), "off_acc": round(off_ok / on_n, 4),
            "balanced_acc": round((on_ok / on_n + off_ok / on_n) / 2, 4)}

def eval_balanced(kind="clean"):
    man = json.loads(Path(r"D:\Cache\stealth_w4\pairs108\pairs_manifest.json").read_text(encoding="utf-8"))
    on_ok = off_ok = n = 0
    for it in man["items"]:
        for suf, truth in (("on", "on"), ("off", "off")):
            p = BAL / f"{it['id']}_{suf}.png"
            if not p.exists(): continue
            img = rd(p)
            if img is None: continue
            x1, y1, x2, y2 = it["box"]
            pad = int(0.10 * max(x2 - x1, y2 - y1))
            crop = img[max(0, y1-pad):min(img.shape[0], y2+pad), max(0, x1-pad):min(img.shape[1], x2+pad)]
            st, _ = decide(lamp_features(degrade(crop, kind)))
            n += 1
            if truth == "on" and st == "on": on_ok += 1
            if truth == "off" and st == "off": off_ok += 1
    half = max(1, len(man["items"]))
    return {"pairs": len(man["items"]), "on_acc": round(on_ok / half, 4), "off_acc": round(off_ok / half, 4),
            "balanced_acc": round((on_ok / half + off_ok / half) / 2, 4)}

# ITS 프레임에서 차량 검출 + 규칙 판정 (학습 없음)
det = YOLO(r"D:\Desktop\Aside\stealth_vehicle_ai\yolov8n.pt")
frames = sorted(ITS.rglob("frame_*.png"))
veh = on = 0
lat = []
for p in frames:
    img = rd(p)
    if img is None: continue
    t0 = time.time()
    r = det.predict(img, imgsz=960, conf=0.30, device=0, verbose=False, workers=0)[0]
    for b in r.boxes:
        if int(b.cls) not in (2, 3, 5, 7): continue
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        if (x2-x1) < 20 or (y2-y1) < 15: continue
        pad = int(0.10 * max(x2-x1, y2-y1))
        crop = img[max(0, y1-pad):min(img.shape[0], y2+pad), max(0, x1-pad):min(img.shape[1], x2+pad)]
        st, _ = decide(lamp_features(crop))
        veh += 1
        if st == "on": on += 1
    lat.append((time.time()-t0)*1000)

res = {
    "rule_on_real_pairs": {k: eval_pairs(k) for k in ("clean", "jpeg", "blur")},
    "rule_on_balanced_pairs": {k: eval_balanced(k) for k in ("clean", "jpeg")},
    "its_frames": {"frames": len(frames), "vehicles": veh, "on_flagged": on, "off_flagged": veh - on,
                   "latency_mean_ms": round(float(np.mean(lat)), 1), "latency_p90_ms": round(float(np.percentile(lat, 90)), 1)},
}
(OUT / "rule_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
