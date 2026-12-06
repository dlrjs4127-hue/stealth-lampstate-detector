import sys
sys.path.insert(0, "src")
sys.path.insert(0, "app")
from observability import analyze_cameras
from stealth_lamp_watch import OnnxDetector

det = OnnxDetector("models/vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
for setdir in [r"D:\Cache\its_night\2026-12-04_2000", r"D:\Cache\its_night\2026-12-06_0430"]:
    rows = analyze_cameras(setdir, det)
    print("==", setdir.split("\\")[-1], "cameras", len(rows))
    for r in rows:
        print(f"{r['camera'][:22]:24s} grade {r['grade']}  veh {r['vehicles']:3d}  "
              f"p50 {r['width_p50']:5.1f}  judge {r['judgeable_ratio']:.3f}")
