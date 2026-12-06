"""실제 ITS 전량에 점광 검출 적용 → 소등 후보 산출·검증 (E48)

점광 규칙(배경 대비 excess≥35)으로 1,045건을 다시 평가한다.
- ON 판정: 점광 있음
- 소등 후보: 점광 없음 + 충분한 크기(≥45px)
후보를 시트로 만들어 실제로 어두운 차인지 눈으로 확인한다.

출력: runs_audit/<stamp>/spot_candidates.csv, candidates_sheet_*.jpg, results/spot_candidates.json
"""
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
import lamp_features as L
from lamp_spot import spot_features

AUD = ROOT / "runs_audit" / "20261206_2221"


def safe(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)[:40]


def main():
    rows = list(csv.DictReader(open(AUD / "detections.csv", encoding="utf-8-sig")))
    frames = {d.name: sorted(d.glob("f_*.png")) for d in (AUD / "frames").iterdir() if d.is_dir()}
    cands, with_spot, no_spot_small = [], 0, 0
    for r in rows:
        cam = safe(r["camera"]); fs = frames.get(cam, [])
        fi = int(r["frame"])
        if fi >= len(fs):
            continue
        img = L.read_image(fs[fi])
        if img is None:
            continue
        box = [int(v) for v in r["box"].strip("[]").split(",")]
        crop = L.crop_with_pad(img, box, 0.10)
        f = spot_features(crop)
        if f is None:
            continue
        w = box[2] - box[0]
        if f["max_excess"] >= 35:
            with_spot += 1
            continue
        if w >= 45:
            cands.append({"camera": r["camera"], "frame": fi, "width": w,
                          "box": "|".join(map(str, box)), "max_excess": f["max_excess"],
                          "max_v": f["max_v"], "n_spot": f["n"], "crop": None})
            cands[-1]["_img"] = crop
        else:
            no_spot_small += 1

    out_dir = AUD / "spot_candidates"
    out_dir.mkdir(exist_ok=True)
    imgs, labels = [], []
    for i, c in enumerate(cands):
        fp = out_dir / f"{i+1:03d}.jpg"
        cv2.imencode(".jpg", c["_img"], [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(fp))
        c["crop"] = f"spot_candidates/{fp.name}"
        imgs.append(c["_img"]); labels.append(f"#{i+1} w{int(c['width'])} ex{c['max_excess']}")
    del_key = "_img"
    for c in cands:
        c.pop(del_key, None)
    with open(AUD / "spot_candidates.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["camera", "frame", "width", "box", "max_excess", "max_v", "n_spot", "crop"])
        w.writeheader(); w.writerows(cands)

    per = 12
    for k in range(0, len(imgs), per):
        chunk = imgs[k:k + per]
        canvas = np.full((math.ceil(len(chunk) / 6) * 172, 6 * 158, 3), 255, np.uint8)
        for j, im in enumerate(chunk):
            rr, cc = divmod(j, 6)
            t = cv2.resize(im, (150, 150), interpolation=cv2.INTER_NEAREST)
            y0 = rr * 172 + 20; x0 = cc * 158 + 4
            canvas[y0:y0 + 150, x0:x0 + 150] = t
            cv2.putText(canvas, labels[k + j], (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
            str(AUD / f"candidates_sheet_{k//per+1}.jpg"))

    summary = {"detections": len(rows), "with_spot": with_spot,
               "candidates_off": len(cands), "small_no_spot": no_spot_small,
               "candidate_rate": round(len(cands) / max(1, len(rows)), 4),
               "sheets": math.ceil(len(imgs) / per) if imgs else 0}
    (ROOT / "results" / "spot_candidates.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
