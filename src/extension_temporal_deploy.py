"""확장 후보 검증 2: ① 47회 수집 전체의 시간대·카메라별 무등화 패턴 ② 야간 눈부심(glare) 지표
③ 이륜차·보행자 동시 관측 ④ CPU(ONNX) 배포 지연

- 각 수집 회차에서 카메라당 1프레임만 사용(12 × 47 ≈ 564프레임)으로 집계 부담을 줄인다.
- 무등화 판정은 규칙(HSV) 사용, 차량 폭 40px 미만은 UNKNOWN으로 분리한다.
"""
import json, time
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2
import ultralytics.utils as uu, ultralytics.utils.checks as chk
uu.ONLINE = False; chk.check_font = lambda *a, **k: None
from ultralytics import YOLO

ROOT = Path(r"D:\Cache\its_night")
OUT = Path(r"D:\Cache\stealth_w4\extend2")
OUT.mkdir(parents=True, exist_ok=True)

def rd(p): return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)

def lamp_state(crop):
    h, w = crop.shape[:2]
    if h < 8 or w < 8: return "unknown"
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    red = ((r - np.maximum(g, b)) > 18) & (r > 65)
    low = red[int(h*0.5):, :]
    m = (red.astype(np.uint8))*255
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    blob = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = float(((hsv[:, :, 2] > 205) & (hsv[:, :, 1] < 75)).mean())
    on = (low.mean() >= 0.004) or (blob >= 32 and red.mean() >= 0.002) or (white >= 0.05)
    return "on" if on else "off"

def hour_of(run_name):
    # 2026-11-20_2000
    try: return int(run_name.split("_")[-1][:2])
    except Exception: return -1

det = YOLO(r"D:\Desktop\Aside\stealth_vehicle_ai\yolov8n.pt")
runs = sorted([d for d in ROOT.iterdir() if d.is_dir()])
agg_hour = defaultdict(lambda: {"veh": 0, "on": 0, "off": 0, "unknown": 0})
agg_cam = defaultdict(lambda: {"veh": 0, "on": 0, "off": 0, "unknown": 0})
other = defaultdict(int)
glare_vals = []
lat = []
used = 0
for run in runs:
    hr = hour_of(run.name)
    camdirs = [d for d in run.iterdir() if d.is_dir()]
    for cd in camdirs:
        frames = sorted(cd.glob("frame_*.png"))[:1]
        if not frames: continue
        img = rd(frames[0])
        if img is None: continue
        used += 1
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        glare_vals.append(float((gray > 245).mean()))
        t0 = time.time()
        r = det.predict(img, imgsz=960, conf=0.30, device=0, verbose=False, workers=0)[0]
        lat.append((time.time()-t0)*1000)
        for b in r.boxes:
            c = int(b.cls)
            if c in (3,): other["motorcycle"] += 1
            elif c == 0: other["person"] += 1
            elif c in (5, 7): other["truck_bus"] += 1
            if c not in (2, 3, 5, 7): continue
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            w, h = x2-x1, y2-y1
            if w < 15 or h < 10: continue
            pad = int(0.10*max(w, h))
            crop = img[max(0, y1-pad):min(img.shape[0], y2+pad), max(0, x1-pad):min(img.shape[1], x2+pad)]
            st = lamp_state(crop) if w >= 40 else "unknown"
            for key in (("hour", hr), ("cam", cd.name)):
                d = agg_hour[hr] if key[0] == "hour" else agg_cam[cd.name]
                d["veh"] += 1
                d[st] += 1

def ratio(d):
    denom = max(1, d["on"] + d["off"])
    return round(d["off"]/denom, 3)

hour_tbl = {h: {**v, "off_ratio_of_decided": ratio(v)} for h, v in sorted(agg_hour.items())}
cam_tbl = {c: {**v, "off_ratio_of_decided": ratio(v)} for c, v in sorted(agg_cam.items(), key=lambda x: -x[1]["veh"])}

# ONNX(CPU) 배포 지연 측정
onnx_res = {}
try:
    export_path = det.export(format="onnx", imgsz=960, opset=12, simplify=False)
    so = __import__("onnxruntime").SessionOptions()
    so.intra_op_num_threads = 4
    sess = __import__("onnxruntime").InferenceSession(export_path, sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    dummy = cv2.resize(rd(sorted((runs[-1]/sorted([d.name for d in runs[-1].iterdir() if d.is_dir()])[0]).glob("frame_*.png"))[0]), (960, 960))
    x = cv2.cvtColor(dummy, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    x = np.transpose(x, (2, 0, 1))[None]
    for _ in range(2): sess.run(None, {inp.name: x})
    ts = []
    for _ in range(5):
        t0 = time.time(); sess.run(None, {inp.name: x}); ts.append((time.time()-t0)*1000)
    onnx_res = {"provider": "CPUExecutionProvider", "imgsz": 960,
                "latency_mean_ms": round(float(np.mean(ts)), 1), "latency_min_ms": round(float(np.min(ts)), 1)}
except Exception as e:
    onnx_res = {"error": f"{type(e).__name__}: {e}"[:300]}

res = {
    "runs": len(runs), "frames_used": used,
    "hours": hour_tbl, "cameras": cam_tbl,
    "other_classes": dict(other),
    "glare": {"mean": round(float(np.mean(glare_vals))*100, 2), "p90": round(float(np.percentile(glare_vals, 90))*100, 2)},
    "gpu_latency_ms": {"mean": round(float(np.mean(lat)), 1), "p90": round(float(np.percentile(lat, 90)), 1)},
    "cpu_onnx": onnx_res,
}
(OUT / "extend3_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("runs", "frames_used", "other_classes", "glare", "gpu_latency_ms", "cpu_onnx")}, ensure_ascii=False, indent=2))
print("hours:", json.dumps(hour_tbl, ensure_ascii=False))
print("cams:", json.dumps({k: v for k, v in list(cam_tbl.items())[:6]}, ensure_ascii=False))
