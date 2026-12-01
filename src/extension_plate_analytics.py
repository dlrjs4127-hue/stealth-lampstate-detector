"""확장 설계 검증: ① 번호판 판독 가능성(픽셀 크기) ② 번호판 후보 검출기(고전 CV) ③ 카메라별 무등화 비율 통계

배경
- ITS 고정 CCTV에서 차량 폭은 중앙 50px 수준 → 번호판은 차량 폭의 약 9~12%로 추정되어 5~6px 높이.
- OCR(상용 ANPR)은 일반적으로 글자 높이 15~20px 이상에서 동작 → 현재 해상도에서 판독 가능한 비율을 먼저 측정해야 한다.
- 판독이 불가능한 구간에서는 '번호판 존재/위치'까지만 기록하고 텍스트는 UNKNOWN으로 두는 것이 정직한 설계다.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2
import ultralytics.utils as uu, ultralytics.utils.checks as chk
uu.ONLINE = False; chk.check_font = lambda *a, **k: None
from ultralytics import YOLO

ITS = Path(r"D:\Cache\its_night\2026-11-20_2000")
OUT = Path(r"D:\Cache\stealth_w4\extend")
OUT.mkdir(parents=True, exist_ok=True)

def rd(p): return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)

det = YOLO(r"D:\Desktop\Aside\stealth_vehicle_ai\yolov8n.pt")

def lamp_on(crop):
    h, w = crop.shape[:2]
    if h < 8 or w < 8: return None
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) > 18) & (r > 65)
    low = red[int(h * 0.5):, :]
    m = (red.astype(np.uint8)) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    blob = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = float(((hsv[:, :, 2] > 205) & (hsv[:, :, 1] < 75)).mean())
    return (low.mean() >= 0.004) or (blob >= 32 and red.mean() >= 0.002) or (white >= 0.05)

def plate_candidate(crop, bbox_rel=(0.15, 0.55, 0.85, 0.98)):
    """차량 크롭 하단에서 밝은 사각형(번호판) 후보를 찾는다(고전 CV)."""
    h, w = crop.shape[:2]
    x1, y1, x2, y2 = int(bbox_rel[0]*w), int(bbox_rel[1]*h), int(bbox_rel[2]*w), int(bbox_rel[3]*h)
    roi = crop[y1:y2, x1:x2]
    if roi.size == 0: return None, 0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw < 8 or ch < 3: continue
        ar = cw / max(1, ch)
        if not (1.6 <= ar <= 6.0): continue          # 번호판 종횡비 범위
        area_ratio = (cw * ch) / float(roi.shape[0] * roi.shape[1])
        if area_ratio < 0.01: continue
        score = area_ratio
        if best is None or score > best[0]:
            best = (score, (x + x1, y + y1, cw, ch))
    return (best[1] if best else None), (best[0] if best else 0.0)

rows = []
cam_stats = defaultdict(lambda: {"vehicles": 0, "on": 0, "off": 0})
plate_est = []
for p in sorted(ITS.rglob("frame_*.png")):
    img = rd(p)
    if img is None: continue
    cam = p.parent.name
    r = det.predict(img, imgsz=960, conf=0.30, device=0, verbose=False, workers=0)[0]
    for b in r.boxes:
        if int(b.cls) not in (2, 3, 5, 7): continue
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        w, h = x2 - x1, y2 - y1
        if w < 20 or h < 15: continue
        pad = int(0.10 * max(w, h))
        crop = img[max(0, y1-pad):min(img.shape[0], y2+pad), max(0, x1-pad):min(img.shape[1], x2+pad)]
        on = lamp_on(crop)
        cam_stats[cam]["vehicles"] += 1
        if on is True: cam_stats[cam]["on"] += 1
        elif on is False: cam_stats[cam]["off"] += 1
        pc, pscore = plate_candidate(crop)
        plate_h_est = round(w * 0.10, 1)      # 번호판 세로 ≈ 차량 폭의 10% 가정(후면)
        plate_est.append({"camera": cam, "vehicle_w": w, "plate_h_est_px": plate_h_est,
                          "plate_candidate": bool(pc), "plate_score": round(pscore, 3)})
        rows.append({"camera": cam, "frame": p.name, "box": [int(x1), int(y1), int(x2), int(y2)],
                     "lamp_on": (None if on is None else bool(on)), "plate_candidate": pc})

plate_h = np.array([x["plate_h_est_px"] for x in plate_est]) if plate_est else np.array([])
res = {
    "frames": len(list(ITS.rglob('frame_*.png'))),
    "vehicles": len(plate_est),
    "plate_height_est_px": {
        "median": float(np.median(plate_h)) if plate_h.size else None,
        "p90": float(np.percentile(plate_h, 90)) if plate_h.size else None,
        "ge12px_ratio": round(float((plate_h >= 12).mean()), 4) if plate_h.size else None,
        "ge20px_ratio": round(float((plate_h >= 20).mean()), 4) if plate_h.size else None,
    },
    "plate_candidate_detected_ratio": round(float(np.mean([x["plate_candidate"] for x in plate_est])), 4) if plate_est else None,
    "lamp_off_ratio_by_camera": {k: round(v["off"] / max(1, v["vehicles"]), 3) for k, v in cam_stats.items()},
    "camera_summary": {k: v for k, v in cam_stats.items()},
}
(OUT / "extend_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "events_preview.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:200]), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2)[:2500])


