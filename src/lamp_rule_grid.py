"""증거 임계값 격자 탐색: 램프 제거 시 뒤집히는가(특이도) + 점등 유지율 (E84)"""
import itertools
import json
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"


def read(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def counts(crop, vmin, smin, red_v, red_d):
    h, w = crop.shape[:2]
    bgr = crop.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    sat = v - bgr.min(axis=2)
    band = slice(int(h * 0.45), h)
    lamp = ((v >= vmin) & (sat >= smin)) | (v >= 235)
    red = (r >= red_v) & ((r - np.maximum(g, b)) >= red_d)
    return int(lamp[band].sum()), int(red[band].sum())


def main():
    ctl = json.loads((RES / "lamp_removal_control.json").read_text(encoding="utf-8"))
    run = ROOT / json.loads((RES / "lamp_census.json").read_text(encoding="utf-8"))["run"]
    rows = ctl["rows"]

    samples = []
    for r in rows:
        src = read(run / "frames" / r["cam"] / r["file"])
        if src is None:
            continue
        x1, y1, x2, y2 = r["box"]
        crop = src[y1:y2, x1:x2]
        bgr = crop.astype(np.int16)
        v = bgr.max(axis=2)
        mn = bgr.min(axis=2)
        m = (((v >= 175) & ((v - mn) >= 35)) | (v >= 225)).astype(np.uint8)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8), 1)
        dead = cv2.inpaint(crop, m, 4, cv2.INPAINT_TELEA) if m.sum() else crop
        samples.append((crop, dead))

    best = []
    for vmin, smin, red_v, red_d, k in itertools.product([180, 190, 200], [40, 55], [160, 175], [40, 55], [3, 4]):
        kept = flipped = 0
        for crop, dead in samples:
            l0, r0 = counts(crop, vmin, smin, red_v, red_d)
            l1, r1 = counts(dead, vmin, smin, red_v, red_d)
            on0 = (l0 >= k) or (r0 >= k)
            on1 = (l1 >= k) or (r1 >= k)
            kept += int(on0)
            flipped += int(on0 and not on1)
        n = len(samples)
        best.append({"vmin": vmin, "smin": smin, "red_v": red_v, "red_d": red_d, "k": k,
                     "on_rate": round(kept / n, 3), "flip_rate": round(flipped / max(kept, 1), 3)})
    best.sort(key=lambda d: (-d["flip_rate"], -d["on_rate"]))
    for b in best[:8]:
        print(b)
    (RES / "lamp_rule_grid.json").write_text(json.dumps(best, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
