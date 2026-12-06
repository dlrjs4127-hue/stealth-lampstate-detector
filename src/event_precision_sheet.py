"""방향 B 실험: 확정 이벤트의 육안 정밀도 측정용 콘택트시트

여러 실행 폴더의 events.jsonl 에서 후보를 모아, 각 이벤트의 차량 크롭을 번호와 함께 타일로 만든다.
사람이 보고 OFF/ON/판정불가를 적으면 정밀도를 계산할 수 있다.
"""
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np

import lamp_features as L

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
FIG = ROOT / "report" / "figs"
RUNS = [
    r"D:\Cache\stealth_w4\final_eval\or_2026-12-04_2000",
    r"D:\Cache\stealth_w4\final_eval\or_2026-12-04_2230",
    r"D:\Cache\stealth_w4\final_eval\or_2026-12-05_2230",
    r"D:\Cache\stealth_w4\its_live_run3",
    r"D:\Cache\stealth_w4\video_demo",
]


def crop_for(run_dir, ev, cache={}):
    """summary.json 의 입력 경로로 원본 프레임을 다시 찾아 이벤트 박스를 잘라낸다."""
    run_dir = str(run_dir)
    if run_dir not in cache:
        summ = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))
        inp = Path(summ["input"])
        if inp.is_file():
            cache[run_dir] = ("video", inp)
        else:
            cache[run_dir] = ("frames", sorted([p for p in inp.rglob("*")
                                                if p.suffix.lower() in (".png", ".jpg")]))
    kind, data = cache[run_dir]
    if kind != "frames":
        return None
    idx = int(ev["frame_index"])
    if idx >= len(data):
        return None
    img = L.read_image(data[idx])
    if img is None:
        return None
    x1, y1, x2, y2 = [int(v) for v in ev["box"]]
    pad = int(0.35 * max(x2 - x1, y2 - y1))
    H, W = img.shape[:2]
    c = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
    return c if c.size else None


def main(limit=24):
    tiles = []
    used = []
    for run in RUNS:
        evp = Path(run) / "events.jsonl"
        if not evp.exists():
            continue
        evs = [json.loads(l) for l in evp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for ev in evs:
            if len(tiles) >= limit:
                break
            c = crop_for(run, ev)
            if c is None:
                continue
            h = 96
            c = cv2.resize(c, (int(c.shape[1] * h / c.shape[0]), h), interpolation=cv2.INTER_NEAREST)
            tile = np.full((h + 18, max(c.shape[1], 90), 3), 255, np.uint8)
            tile[18:, :c.shape[1]] = c
            cv2.putText(tile, f"#{len(tiles)+1}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0),
                        1, cv2.LINE_AA)
            tiles.append(tile)
            used.append({"n": len(tiles), "run": Path(run).name, "camera": ev.get("camera"),
                         "box": ev.get("box"), "evidence": ev.get("evidence")})
    if not tiles:
        print("no events")
        return
    cols = 6
    rows = math.ceil(len(tiles) / cols)
    W = max(t.shape[1] for t in tiles) + 6
    H = max(t.shape[0] for t in tiles) + 6
    sheet = np.full((rows * H, cols * W, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * H:r * H + t.shape[0], c * W:c * W + t.shape[1]] = t
    cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
        str(FIG / "event_precision_sheet.jpg"))
    (ROOT / "results" / "event_sheet_index.json").write_text(
        json.dumps(used, ensure_ascii=False, indent=2), encoding="utf-8")
    print("tiles", len(tiles))


if __name__ == "__main__":
    main()
