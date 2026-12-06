import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\src")
import lamp_features as L
from lamp_core import core_lamp

AUD = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\runs_audit\20261206_2221")
RES = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\results")


def safe(n):
    return "".join(c if c.isalnum() else "_" for c in n)[:40]


def main():
    rows = list(csv.DictReader(open(AUD / "detections.csv", encoding="utf-8-sig")))
    frames = {d.name: sorted(d.glob("f_*.png")) for d in (AUD / "frames").iterdir() if d.is_dir()}
    on = 0
    cand = []
    small = 0
    for r in rows:
        fs = frames.get(safe(r["camera"]), [])
        fi = int(r["frame"])
        if fi >= len(fs):
            continue
        img = L.read_image(fs[fi])
        if img is None:
            continue
        box = [int(v) for v in r["box"].strip("[]").split(",")]
        crop = L.crop_with_pad(img, box, 0.10)
        core = core_lamp(crop)
        w = box[2] - box[0]
        if core is not None:
            on += 1
        elif w >= 45:
            cand.append({"camera": r["camera"], "frame": fi, "w": w, "box": r["box"], "img": crop})
        else:
            small += 1
    print("on", on, "cand", len(cand), "small", small)

    d = AUD / "core_candidates"
    d.mkdir(exist_ok=True)
    imgs = []
    labels = []
    for i, c in enumerate(cand, 1):
        cv2.imencode(".jpg", c["img"], [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(d / f"{i:03d}.jpg"))
        imgs.append(c["img"])
        labels.append("#%d w%d" % (i, int(c["w"])))

    per = 12
    for k in range(0, len(imgs), per):
        chunk = imgs[k:k + per]
        canvas = np.full((math.ceil(len(chunk) / 6) * 172, 6 * 158, 3), 255, np.uint8)
        for j, im in enumerate(chunk):
            rr, cc = divmod(j, 6)
            t = cv2.resize(im, (150, 150), interpolation=cv2.INTER_NEAREST)
            y0 = rr * 172 + 20
            x0 = cc * 158 + 4
            canvas[y0:y0 + 150, x0:x0 + 150] = t
            cv2.putText(canvas, labels[k + j], (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
            str(AUD / f"core_sheet_{k//per+1}.jpg"))

    out = {"detections": len(rows), "with_core": on, "candidates": len(cand), "small": small,
           "candidate_rate": round(len(cand) / max(1, len(rows)), 4)}
    RES.joinpath("core_candidates.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
