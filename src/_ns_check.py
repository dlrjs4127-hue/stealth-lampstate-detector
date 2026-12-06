import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))
from stealth_lamp_watch import run

frames = sorted(Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\runs_console\_경부선_서초\frames").glob("*.png"))
print("frames", len(frames))
args = Namespace(input=str(frames[0].parent), out=r"D:\Cache\stealth_w4\ns_check",
                 detector=str(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx"),
                 lamp_cnn=str(ROOT / "models" / "lamp_cnn_96.onnx"), no_cnn=False,
                 combine="rescue", view="rear", state_model="stack", min_judge_width=60,
                 conf=0.30, imgsz=960, fps=0, stride=1, camera="서초", save_annotated=False)
s = run(args)
print({k: s[k] for k in ("vehicles", "on", "off", "unknown", "events")})
