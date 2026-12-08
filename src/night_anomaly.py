"""밤길 이상징후 탐색 (E70) — 차량 등화 판정을 '야간 도로 위험 이벤트'로 확장

기존 파이프라인은 차량 등화만 봤다. 이 모듈은 같은 ITS 스트림에서
사람·이륜차·정지 차량·도로 위 물체·카메라 이상까지 한 번에 훑는다.

산출물(runs_anomaly/<stamp>/):
  frames/<cam>/f_*.png     원본 프레임(2fps)
  crops/<cam>/*.jpg        이벤트 크롭(번호판 마스킹)
  events.csv               이벤트 목록(유형·위험도·특징)
  summary.json             유형/카메라 집계, 프레임 품질
  sheet.jpg                이벤트 콘택트시트

사용
  python src/night_anomaly.py --cameras 8 --seconds 20 --fps 2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from plate_masking import PlateDetector, protect as plate_protect  # noqa: E402
from lamp_signature import lamp_signature  # noqa: E402
from state_models import ContrastState, StackState  # noqa: E402
from stealth_lamp_watch import LampCNN  # noqa: E402

API = "https://openapi.its.go.kr:9443/cctvInfo"
SECRETS = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\config\secrets.local.json")
OUT = ROOT / "runs_anomaly"
RES = ROOT / "results"

COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]
VEHICLE = {2, 5, 7}
PREFERRED = ["판교분기점", "서초", "상적교", "성남요금소", "죽전휴게소", "송파", "복정교", "광교산로",
             "달래내1", "성남", "양재", "서서울영업소", "조남분기점", "안산"]


def api_key() -> str:
    return str(json.loads(SECRETS.read_text(encoding="utf-8")).get("its_api_key", "")).strip()


def cameras() -> list[dict]:
    key = api_key()
    bbox = "minX=126.80&maxX=127.25&minY=37.30&maxY=37.70"
    url = f"{API}?apiKey={urllib.parse.quote(key)}&type=json&cctvType=2&getType=json&{bbox}"
    with urllib.request.urlopen(url, timeout=25) as r:
        return json.loads(r.read().decode("utf-8")).get("response", {}).get("data", [])


def pick(cams: list[dict], n: int) -> list[dict]:
    out: list[dict] = []
    for pat in PREFERRED:
        for c in cams:
            if pat in c["cctvname"] and c not in out:
                out.append(c)
                break
        if len(out) >= n:
            break
    return out[:n]


def grab(cam: dict, seconds: int, fps: int, dst: Path) -> list[Path]:
    dst.mkdir(parents=True, exist_ok=True)
    mp4 = dst / "clip.mp4"
    req = urllib.request.Request(cam["cctvurl"], headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.time()
    chunks, total = [], 0
    with urllib.request.urlopen(req, timeout=15) as r:
        while time.time() - t0 < seconds and total < 12 * 1024 * 1024:
            b = r.read(262144)
            if not b:
                break
            chunks.append(b)
            total += len(b)
    mp4.write_bytes(b"".join(chunks))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", f"fps={fps}",
                    str(dst / "f_%03d.png")], check=False, capture_output=True, timeout=120)
    return sorted(dst.glob("f_*.png"))


class MultiDetector:
    """COCO 80클래스 ONNX 검출기(letterbox + NMS). 클래스를 버리지 않는다."""

    def __init__(self, path: Path, imgsz: int = 960, conf: float = 0.25, iou: float = 0.45):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.imgsz, self.conf, self.iou = imgsz, conf, iou

    def __call__(self, img: np.ndarray) -> list[dict]:
        h, w = img.shape[:2]
        s = self.imgsz / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        dy, dx = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[dy:dy + nh, dx:dx + nw] = r
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        p = np.squeeze(self.sess.run(None, {self.inp: x})[0])
        if p.ndim != 2:
            return []
        if p.shape[0] < p.shape[1]:
            p = p.T
        boxes, cls_scores = p[:, :4], p[:, 4:]
        cls = cls_scores.argmax(1)
        score = cls_scores.max(1)
        keep = score >= self.conf
        if not keep.any():
            return []
        boxes, score, cls = boxes[keep], score[keep], cls[keep]
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
        dets = []
        idx = cv2.dnn.NMSBoxes(xyxy.tolist(), score.tolist(), self.conf, self.iou)
        for i in np.array(idx).flatten():
            x1, y1, x2, y2 = xyxy[i]
            x1 = int(np.clip((x1 - dx) / s, 0, w - 1))
            x2 = int(np.clip((x2 - dx) / s, 0, w - 1))
            y1 = int(np.clip((y1 - dy) / s, 0, h - 1))
            y2 = int(np.clip((y2 - dy) / s, 0, h - 1))
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue
            dets.append({"box": [x1, y1, x2, y2], "score": float(score[i]),
                         "cls": int(cls[i]), "name": COCO[int(cls[i])]})
        return dets


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(ua, 1)


def frame_quality(gray: np.ndarray) -> dict:
    return {"lum": float(gray.mean()), "contrast": float(gray.std()),
            "sharp": float(cv2.Laplacian(gray, cv2.CV_64F).var())}


def crop_stats(img: np.ndarray, box) -> dict:
    x1, y1, x2, y2 = box
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return {"lum": 0.0, "contrast": 0.0}
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
    return {"lum": float(g.mean()), "contrast": float(g.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", type=int, default=8)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--fps", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-object", type=int, default=900,
                    help="비차량·비보행 물체로 인정할 최소 면적(px^2)")
    ap.add_argument("--stamp", default=None)
    ap.add_argument("--reuse", default=None, help="기존 run 디렉터리의 frames 재사용")
    ap.add_argument("--postproc", action="store_true", help="ROI·중첩·면적·신뢰도 후처리 적용")
    a = ap.parse_args()

    stamp = a.stamp or time.strftime("%Y%m%d_%H%M")
    base = OUT / stamp
    base.mkdir(parents=True, exist_ok=True)

    det = MultiDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", conf=a.conf)
    cnn = LampCNN(ROOT / "models" / "lamp_cnn_96.onnx")
    con = ContrastState()
    st = StackState()
    plate = PlateDetector()

    cams = pick(cameras(), a.cameras)
    print("cameras:", [c["cctvname"] for c in cams], flush=True)

    events: list[dict] = []
    quality: dict[str, list] = {}
    per_cam_counts: dict[str, dict] = {}
    sheet_imgs: list = []
    sheet_labels: list = []
    n_frames = 0

    for cam in cams:
        name = cam["cctvname"]
        safe = "".join(ch if ch.isalnum() else "_" for ch in name)[:40]
        print("fetch", name, flush=True)
        if a.reuse:
            src = Path(a.reuse) / "frames" / safe
            frames = sorted(src.glob("f_*.png")) if src.exists() else []
            if frames:
                (base / "frames").mkdir(parents=True, exist_ok=True)
                try:
                    os.symlink(src, base / "frames" / safe, target_is_directory=True)
                except OSError:
                    pass
        else:
            frames = grab(cam, a.seconds, a.fps, base / "frames" / safe)
        if not frames:
            print("  no frames", flush=True)
            continue
        crop_dir = base / "crops" / safe
        crop_dir.mkdir(parents=True, exist_ok=True)
        quality[name] = []
        counts = {"frames": 0, "det": 0, "person": 0, "two_wheel": 0, "vehicle": 0,
                  "object": 0, "stopped": 0, "lamp_off": 0}
        tracks: list[dict] = []
        for fi, fp in enumerate(frames):
            raw = np.fromfile(str(fp), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                continue
            n_frames += 1
            counts["frames"] += 1
            H, W = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            q = frame_quality(gray)
            quality[name].append(q)
            dets = det(img)
            if a.postproc:
                veh_boxes = [d["box"] for d in dets if d["cls"] in VEHICLE]
                keepd = []
                for d in dets:
                    x1, y1, x2, y2 = d["box"]
                    area = (x2 - x1) * (y2 - y1)
                    if d["cls"] in VEHICLE:
                        keepd.append(d); continue
                    if y2 / H < 0.35 or area > 0.06 * W * H:
                        continue
                    if d["cls"] == 0 and d["score"] < 0.35:
                        continue
                    if any(iou(d["box"], vb) > 0.20 for vb in veh_boxes):
                        continue
                    keepd.append(d)
                dets = keepd
            counts["det"] += len(dets)
            for d in dets:
                d["feat"] = crop_stats(img, d["box"])
                d["y2_rel"] = d["box"][3] / H
                d["w"] = d["box"][2] - d["box"][0]
                d["h"] = d["box"][3] - d["box"][1]
                d["area"] = d["w"] * d["h"]
            # 트랙 연결
            for d in dets:
                best, best_iou = None, 0.0
                for t in tracks:
                    if t["cls"] != d["cls"] or t["last"] != fi - 1:
                        continue
                    v = iou(t["box"], d["box"])
                    if v > best_iou:
                        best, best_iou = t, v
                if best is not None and best_iou >= 0.3:
                    best["last"] = fi
                    best["n"] += 1
                    best["box"] = d["box"]
                    best["disp"] = max(best["disp"], math.hypot(
                        (d["box"][0] + d["box"][2]) / 2 - (best["ox"] + best["ox2"]) / 2,
                        (d["box"][1] + d["box"][3]) / 2 - (best["oy"] + best["oy2"]) / 2))
                else:
                    tracks.append({"cls": d["cls"], "name": d["name"], "first": fi, "last": fi,
                                   "n": 1, "box": d["box"], "disp": 0.0,
                                   "ox": d["box"][0], "ox2": d["box"][2],
                                   "oy": d["box"][1], "oy2": d["box"][3]})

            for d in dets:
                cls_id, nm = d["cls"], d["name"]
                box, feat = d["box"], d["feat"]
                kind, risk, note = None, 0, []
                if cls_id == 0:
                    counts["person"] += 1
                    kind = "PERSON"
                    risk = 55 + (12 if d["y2_rel"] > 0.62 else 0) + (12 if feat["lum"] < 45 else 0) \
                        + (8 if d["h"] < 28 else 0)
                    if d["y2_rel"] > 0.62:
                        note.append("도로 안쪽")
                    if feat["lum"] < 45:
                        note.append("저조도(반사 없음 추정)")
                    if d["h"] < 28:
                        note.append(f"원거리 {d['h']}px")
                elif cls_id in (1, 3):
                    counts["two_wheel"] += 1
                    kind = "TWO_WHEEL"
                    risk = 48 + (12 if d["y2_rel"] > 0.62 else 0) + (10 if feat["lum"] < 45 else 0)
                    note.append(nm)
                elif cls_id in VEHICLE:
                    counts["vehicle"] += 1
                    if d["w"] >= 40:
                        sig = lamp_signature(img[box[1]:box[3], box[0]:box[2]]) or {}
                        p_cnn = float(cnn.p_on(img[box[1]:box[3], box[0]:box[2]]))
                        p_con = float(con.p_on(img[box[1]:box[3], box[0]:box[2]]))
                        p_st = float(st.p_on(p_cnn, p_con))
                        votes = int(bool(sig.get("has_lamp"))) + int(p_cnn >= 0.5) \
                            + int(p_con >= 0.5) + int(p_st >= 0.5)
                        if votes >= 3:
                            kind = "LAMP_OFF"
                            counts["lamp_off"] += 1
                            risk = 72
                            note.append(f"합의 {votes}/4")
                        d["votes"] = votes
                else:
                    if d["area"] >= a.min_object and d["y2_rel"] > (0.45 if not a.postproc else 0.55):
                        counts["object"] += 1
                        kind = "ROAD_OBJECT"
                        risk = 45 + (15 if d["y2_rel"] > 0.65 else 0)
                        note.append(nm)
                if kind is None:
                    continue
                x1, y1, x2, y2 = box
                pad = 6
                crop = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
                if crop.size == 0:
                    continue
                crop, _ = plate_protect(crop, detector=plate)
                fn = f"{safe}_{fi:03d}_{kind}_{cls_id}.jpg"
                cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(crop_dir / fn))
                ev = {"camera": name, "frame": fi, "kind": kind, "cls": nm,
                      "conf": round(d["score"], 3), "box": box, "w": d["w"], "h": d["h"],
                      "y2_rel": round(d["y2_rel"], 3), "lum": round(feat["lum"], 1),
                      "risk": int(round(risk)), "note": " / ".join(note),
                      "crop": str((crop_dir / fn).relative_to(base))}
                events.append(ev)
                if len(sheet_imgs) < 48 and kind in ("PERSON", "TWO_WHEEL", "ROAD_OBJECT"):
                    sheet_imgs.append(crop)
                    sheet_labels.append(f"{kind} {ev['risk']}")
        # 정지 차량: 같은 트랙이 3초 이상 움직이지 않음
        for t in tracks:
            if t["cls"] in VEHICLE and t["n"] >= max(4, a.fps * 3) and t["disp"] < 6:
                counts["stopped"] += 1
                events.append({"camera": name, "frame": t["last"], "kind": "STOPPED",
                               "cls": t["name"], "conf": 1.0, "box": t["box"],
                               "w": t["box"][2] - t["box"][0], "h": t["box"][3] - t["box"][1],
                               "y2_rel": 0.0, "lum": 0.0, "risk": 60,
                               "note": f"{t['n']}프레임 정지(이동 {t['disp']:.0f}px)", "crop": ""})
        per_cam_counts[name] = counts
        print("  ", counts, flush=True)

    # 카메라 품질
    qual = {}
    for name, rows in quality.items():
        if not rows:
            continue
        lums = np.array([r["lum"] for r in rows])
        cs = np.array([r["contrast"] for r in rows])
        sh = np.array([r["sharp"] for r in rows])
        qual[name] = {"frames": len(rows), "lum_med": round(float(np.median(lums)), 1),
                      "contrast_med": round(float(np.median(cs)), 1),
                      "sharp_med": round(float(np.median(sh)), 1),
                      "dark_share": round(float((lums < 12).mean()), 3),
                      "blur_share": round(float((sh < 3).mean()), 3)}

    events.sort(key=lambda e: -e["risk"])
    with (base / "events.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(events[0].keys()) if events else ["camera"])
        w.writeheader()
        w.writerows(events)

    by_kind: dict[str, int] = {}
    for e in events:
        by_kind[e["kind"]] = by_kind.get(e["kind"], 0) + 1
    summary = {"stamp": stamp, "cameras": [c["cctvname"] for c in cams],
               "frames": n_frames, "events": len(events), "by_kind": by_kind,
               "per_camera": per_cam_counts, "quality": qual,
               "settings": {"fps": a.fps, "seconds": a.seconds, "conf": a.conf, "postproc": bool(a.postproc),
                            "imgsz": 960, "min_object": a.min_object}}
    (base / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")

    if sheet_imgs:
        cols, cell = 8, 150
        rows = math.ceil(len(sheet_imgs) / cols)
        canvas = np.full((rows * (cell + 20), cols * (cell + 8), 3), 255, np.uint8)
        for i, im in enumerate(sheet_imgs):
            r, c = divmod(i, cols)
            t = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_NEAREST)
            y0, x0 = r * (cell + 20) + 18, c * (cell + 8) + 4
            canvas[y0:y0 + cell, x0:x0 + cell] = t
            cv2.putText(canvas, sheet_labels[i], (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(base / "sheet.jpg"))

    print(json.dumps({"frames": n_frames, "events": len(events), "by_kind": by_kind},
                     ensure_ascii=False), flush=True)
    print("out", base, flush=True)


if __name__ == "__main__":
    main()
