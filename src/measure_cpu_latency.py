"""ONNX 모델 CPU 지연 측정 (onnxruntime 없이 OpenCV dnn 백엔드 사용)"""
import json, time
from pathlib import Path
import numpy as np, cv2

ONNX = r"D:\Desktop\Aside\stealth_vehicle_ai\yolov8n.onnx"
IMG = None
for p in sorted(Path(r"D:\Cache\its_night\2026-12-01_0430").rglob("frame_*.png"))[:1]:
    IMG = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)

net = cv2.dnn.readNetFromONNX(ONNX)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
img = cv2.resize(IMG, (960, 960))
blob = cv2.dnn.blobFromImage(img, 1/255.0, (960, 960), swapRB=True, crop=False)
net.setInput(blob)
for _ in range(2):
    net.forward()
ts = []
for _ in range(5):
    t0 = time.time(); net.forward(); ts.append((time.time()-t0)*1000)
res = {"backend": "OpenCV DNN CPU", "imgsz": 960, "latency_mean_ms": round(float(np.mean(ts)), 1),
       "latency_min_ms": round(float(np.min(ts)), 1), "threads": cv2.getNumThreads()}
Path(r"D:\Cache\stealth_w4\extend2\cpu_latency.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False))
