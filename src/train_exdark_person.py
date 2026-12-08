"""ExDark People 로 야간 보행자 검출기를 파인튜닝한다 (E77)

목적: 야간 ITS 프레임에서 '사람'이 실제로 잡히는지 확인한다.
기존 검출기는 COCO 일반 모델이라 야간·원거리 사람에서 오탐(기둥·표지)이 많았다.
ExDark(야간 벤치마크)의 People 라벨로 yolov8n을 다시 학습시켜 비교한다.

사용
  python src/train_exdark_person.py --epochs 25 --imgsz 512
산출물
  data/exdark_person/{images,labels}/{train,val}
  models/exdark_person_yolov8n.pt
  results/exdark_train.json
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
SRC = Path(r"D:\Cache\exdark")
DATA = ROOT / "data" / "exdark_person"
MODELS = ROOT / "models"


def parse_ann(p: Path) -> list[tuple]:
    boxes = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        if len(parts) < 5 or parts[0] != "People":
            continue
        boxes.append(tuple(int(float(v)) for v in parts[1:5]))
    return boxes


def build() -> tuple[int, int]:
    img_root = SRC / "ExDark"
    ann_root = SRC / "ExDark_Annno" / "People"
    pairs = []
    for ann in sorted(ann_root.glob("*.txt")):
        name = ann.stem if ann.stem.lower().endswith(".jpg") else ann.stem + ".jpg"
        for cls_dir in img_root.iterdir():
            if not cls_dir.is_dir():
                continue
            img = cls_dir / name
            if img.exists():
                boxes = parse_ann(ann)
                if boxes:
                    pairs.append((img, boxes))
                break
    random.Random(7).shuffle(pairs)
    n_val = max(40, int(len(pairs) * 0.2))
    split = {"val": pairs[:n_val], "train": pairs[n_val:]}

    if DATA.exists():
        shutil.rmtree(DATA)
    for part, items in split.items():
        (DATA / "images" / part).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / part).mkdir(parents=True, exist_ok=True)
        for img, boxes in items:
            shutil.copy2(img, DATA / "images" / part / img.name)
            w, h = _size(img)
            lines = []
            for (l, t, bw, bh) in boxes:
                cx, cy = (l + bw / 2) / w, (t + bh / 2) / h
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            (DATA / "labels" / part / (img.stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    yml = DATA / "dataset.yaml"
    yml.write_text(f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n",
                   encoding="utf-8")
    return len(split["train"]), len(split["val"])


def _size(p: Path) -> tuple[int, int]:
    import cv2
    import numpy as np
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img.shape[1], img.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    n_tr, n_val = build()
    print(f"dataset: train {n_tr} / val {n_val}")

    from ultralytics import YOLO
    MODELS.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n.pt")
    r = model.train(data=str(DATA / "dataset.yaml"), epochs=a.epochs, imgsz=a.imgsz,
                    batch=a.batch, device="cpu", workers=4, plots=False, verbose=True,
                    project=str(ROOT / "runs_train"), name="exdark_person", exist_ok=True)
    best = Path(r.save_dir) / "weights" / "best.pt"
    dst = MODELS / "exdark_person_yolov8n.pt"
    if best.exists():
        shutil.copy2(best, dst)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "exdark_train.json").write_text(json.dumps({
        "train": n_tr, "val": n_val, "epochs": a.epochs, "imgsz": a.imgsz,
        "weights": str(dst), "map50": getattr(r, "results_dict", {}).get("metrics/mAP50(B)"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", dst)


if __name__ == "__main__":
    main()
