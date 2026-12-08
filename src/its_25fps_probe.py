"""ITS 인증키 상태 점검 + 승인 시 25fps 시간축 실험 자동 실행

1) 키 상태 확인 (cctvType=2, 소bbox)
2) 정상이면: 선호 카메라 6대에서 20초 클립 수신 → ffmpeg로 20fps 프레임 추출
3) v1/F/G 단일 프레임 vs 3·5프레임 다수결(추적) 측정
4) results/night_video_its.json + D:\\Cache\\its_probe.log 갱신

키가 401(4001 한도 / 4005 미승인)이면 상태만 기록하고 종료한다.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
SECRETS = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\config\secrets.local.json")
LOG = Path(r"D:\Cache\its_probe.log")
WORK = Path(r"D:\Cache\its_video")
API = "https://openapi.its.go.kr:9443/cctvInfo"
PREFERRED = ["판교분기점", "서초", "상적교", "성남요금소", "달래내1", "양재"]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def key() -> str:
    return str(json.loads(SECRETS.read_text(encoding="utf-8")).get("its_api_key", "")).strip()


def call(k: str, bbox: str = "minX=126.80&maxX=127.25&minY=37.30&maxY=37.70"):
    url = f"{API}?apiKey={urllib.parse.quote(k)}&type=json&cctvType=2&getType=json&{bbox}"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def status(k: str) -> tuple[int, str]:
    try:
        d = call(k)
        h = d.get("response", {}).get("header", {})
        code = int(h.get("resultCode", -1))
        return code, str(h.get("resultMsg", ""))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")
        try:
            h = json.loads(body).get("header", {})
            return int(h.get("resultCode", -1)), str(h.get("resultMsg", ""))
        except Exception:
            return e.code, body[:120]
    except Exception as e:  # noqa: BLE001
        return -1, str(e)


def evidence(c, red):
    import numpy as np
    bgr = c.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    v = bgr.max(axis=2)
    s = v - bgr.min(axis=2)
    white = ((v >= 190) & (s >= 40)) | (v >= 235)
    if red:
        return white | ((r >= 130) & ((r - np.maximum(g, b)) >= 20))
    return white | ((r >= 175) & ((r - np.maximum(g, b)) >= 40))


def run_experiment(cams: list[dict]) -> dict:
    import cv2
    import numpy as np
    from ultralytics import YOLO

    det = YOLO("yolov8n.pt")
    WORK.mkdir(parents=True, exist_ok=True)
    singles = {"F": [0, 0], "G": [0, 0]}
    conf3 = {"F": [0, 0], "G": [0, 0]}
    conf5 = {"F": [0, 0], "G": [0, 0]}
    meta = []

    for cam in cams:
        url = cam.get("cctvurl", "")
        if not url:
            continue
        name = cam.get("cctvname", "cam")
        res = cam.get("cctvresolution", "?")
        dst = WORK / f"c{len(meta):02d}"
        dst.mkdir(parents=True, exist_ok=True)
        mp4 = dst / "clip.mp4"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            t0, chunks, total = time.time(), [], 0
            with urllib.request.urlopen(req, timeout=20) as r:
                while time.time() - t0 < 20 and total < 24 * 1024 * 1024:
                    b = r.read(262144)
                    if not b:
                        break
                    chunks.append(b)
                    total += len(b)
            mp4.write_bytes(b"".join(chunks))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", "fps=20",
                            str(dst / "v_%03d.png")], capture_output=True, timeout=180)
        except Exception as e:  # noqa: BLE001
            log(f"clip failed {name}: {e}")
            continue
        frames = sorted(dst.glob("v_*.png"))
        if len(frames) < 6:
            log(f"too few frames {name}: {len(frames)}")
            continue
        imgs = [cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR) for f in frames[:60]]
        imgs = [im for im in imgs if im is not None]
        if len(imgs) < 6:
            continue
        bg = np.median(np.stack(imgs).astype(np.float32), axis=0)

        def cnt(im, box, red):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(im.shape[1], x2), min(im.shape[0], y2)
            c = im[y1:y2, x1:x2]
            if c.size == 0:
                return 0
            ev = evidence(c, red)
            ev[: int(c.shape[0] * 0.45)] = False
            g = c.max(axis=2).astype(np.float32)
            base = cv2.medianBlur(c.max(axis=2), 7).astype(np.float32)
            keep = (g - base) >= 22
            keep &= bg[y1:y2, x1:x2].max(axis=2) < 150
            return int((ev & keep).sum())

        per = []
        for im in imgs:
            r = det.predict(im, imgsz=640, conf=0.35, classes=[2, 5, 7], verbose=False)[0]
            boxes, sc = [], {"F": [], "G": []}
            for b in r.boxes.xyxy:
                bx = [float(v) for v in b]
                if bx[2] - bx[0] < 14 or bx[3] - bx[1] < 10:
                    continue
                boxes.append(bx)
                fv, gv = cnt(im, bx, False), cnt(im, bx, True)
                sc["F"].append(fv)
                sc["G"].append(gv)
                for k, v in (("F", fv), ("G", gv)):
                    singles[k][0] += int(v >= 3)
                    singles[k][1] += 1
            per.append({"boxes": boxes, "sc": sc})

        def iou(a, b):
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / ua if ua > 0 else 0.0

        for i in range(2, len(per) - 2):
            mid = per[i]
            for k in ("F", "G"):
                for bi, b in enumerate(mid["boxes"]):
                    v3, m3 = int(mid["sc"][k][bi] >= 3), 0
                    for j in (i - 1, i + 1):
                        for bj, b2 in enumerate(per[j]["boxes"]):
                            if iou(b, b2) > 0.3:
                                m3 += 1
                                v3 += int(per[j]["sc"][k][bj] >= 3)
                    if m3:
                        conf3[k][0] += int(v3 >= 2)
                        conf3[k][1] += 1
                    v5, m5 = int(mid["sc"][k][bi] >= 3), 0
                    for j in (i - 2, i - 1, i + 1, i + 2):
                        for bj, b2 in enumerate(per[j]["boxes"]):
                            if iou(b, b2) > 0.3:
                                m5 += 1
                                v5 += int(per[j]["sc"][k][bj] >= 3)
                    if m5 >= 2:
                        conf5[k][0] += int(v5 >= 3)
                        conf5[k][1] += 1
        meta.append({"cam": name, "res": res, "frames": len(imgs)})
        log(f"processed {name} res={res} frames={len(imgs)}")

    def rate(d, k):
        return round(d[k][0] / max(1, d[k][1]), 3)

    out = {
        "cams": meta,
        "single": {k: {"rate": rate(singles, k), "n": singles[k][1]} for k in ("F", "G")},
        "conf3": {k: {"rate": rate(conf3, k), "n": conf3[k][1]} for k in ("F", "G")},
        "conf5": {k: {"rate": rate(conf5, k), "n": conf5[k][1]} for k in ("F", "G")},
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    RES.mkdir(exist_ok=True)
    (RES / "night_video_its.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main() -> None:
    k = key()
    code, msg = status(k)
    log(f"key status {code} {msg}")
    if code != 0:
        log("SOON: 키가 승인/한도 상태가 아니므로 수집을 건너뜁니다.")
        return
    d = call(k)
    cams = d.get("response", {}).get("data", [])
    picked = []
    for pat in PREFERRED:
        for c in cams:
            if pat in c.get("cctvname", "") and c not in picked:
                picked.append(c)
                break
    picked = picked[:6]
    if not picked:
        log("no cameras matched")
        return
    log(f"collecting {len(picked)} cameras at 20fps for 20s each")
    out = run_experiment(picked)
    log("RESULT " + json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
