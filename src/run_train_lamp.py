import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["YOLO_VERBOSE"] = "False"
sys.path.insert(0, str(Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\src")))

import torch

torch.set_num_threads(4)

import json
import shutil

from ultralytics import YOLO

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
DATA = Path(r"D:\Cache\lamp_det_dataset")
LOG = Path(r"D:\Cache\lamp_det_runs\train.log")
LOG.parent.mkdir(parents=True, exist_ok=True)


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(str(msg) + "\n")
    print(msg, flush=True)


if __name__ == "__main__":
    log("start train")
    m = YOLO("yolov8n.pt")
    res = m.train(data=str(DATA / "data.yaml"), epochs=30, imgsz=128, batch=24, device="cpu",
                  workers=0, project=str(Path(r"D:\Cache\lamp_det_runs")), name="v2",
                  exist_ok=True, plots=False, seed=0, verbose=False, cache=False)
    best = Path(r"D:\Cache\lamp_det_runs\v2\weights\best.pt")
    log(f"best {best} exists={best.exists()}")
    if best.exists():
        shutil.copy2(best, ROOT / "models" / "lamp_det.pt")
        try:
            onnx = YOLO(str(best)).export(format="onnx", imgsz=128, opset=12)
            shutil.copy2(onnx, ROOT / "models" / "lamp_det.onnx")
            log(f"onnx {onnx}")
        except Exception as e:
            log(f"onnx fail {e}")
    log("done")
