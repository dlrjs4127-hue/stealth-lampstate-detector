"""실차 ON/OFF 대응쌍 데이터 로더 + 그룹 분할 (모든 최종 평가 스크립트 공용)"""
import csv
import hashlib
from pathlib import Path

PAIR_DIR = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\REBUILD_V4\data\synthesis"
                r"\paired_night_aug_v1\run_20261103_v1")
BAL_DIR = Path(r"D:\Cache\stealth_w4\pairs108")
RES = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\results")
RES.mkdir(parents=True, exist_ok=True)


def split_of(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train"
    if h < 85:
        return "val"
    return "test"


def load_pairs():
    rows = list(csv.DictReader(open(PAIR_DIR / "AUGMENTED_PAIRS.csv", encoding="utf-8-sig")))
    items = []
    for r in rows:
        on_rel, off_rel = r.get("on_image_relpath"), r.get("off_image_relpath")
        if not on_rel or not off_rel:
            continue
        on_p = PAIR_DIR / "images" / Path(on_rel).name
        off_p = PAIR_DIR / "images" / Path(off_rel).name
        if not (on_p.exists() and off_p.exists()):
            continue
        key = on_p.stem.replace("_on", "")
        items.append({"key": key, "split": split_of(key), "on": on_p, "off": off_p})
    return items
