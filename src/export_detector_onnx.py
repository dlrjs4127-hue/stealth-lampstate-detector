"""배포용 모델 export: 차량 검출기(.pt) → ONNX

- 1클래스 vehicle 검출기(YOLO26n, E11에서 학습)를 ONNX로 변환해 torch 없이 실행 가능하게 만든다.
- 입력 해상도를 고정(960 / 640)해 두고, 프로그램은 해상도별 모델을 그대로 쓴다.
  (12/01 관찰: 960으로 export한 모델은 640 입력에서 reshape 오류 → 크기별 export 필요)
"""
import json
from pathlib import Path

import torch
from ultralytics import YOLO

PT = Path(r"D:\Cache\stealth_w4\y26_1cls\runs\s1_1cls\weights\best.pt")
OUT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\models")
OUT.mkdir(exist_ok=True, parents=True)


def main():
    meta = {}
    model = YOLO(str(PT))
    meta["classes"] = model.names
    meta["source"] = str(PT)
    for imgsz in (960, 640):
        p = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
        dst = OUT / f"vehicle_1cls_{imgsz}.onnx"
        Path(p).replace(dst)
        meta[f"onnx_{imgsz}"] = {"path": dst.name, "bytes": dst.stat().st_size}
        print("exported", dst, dst.stat().st_size, flush=True)
    (OUT / "detector_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
