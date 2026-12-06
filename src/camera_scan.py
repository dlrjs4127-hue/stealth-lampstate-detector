"""ITS 카메라 일괄 스캔 — 관측 가능성 등급 랭킹

여러 카메라의 라이브 스트림에서 짧게 샘플을 받아, 등화 판정이 가능한 카메라를 순위로 뽑는다.
"어디에 이 기술을 쓸 수 있는가"에 대한 운영적 답을 만드는 도구.

실행
    python src/camera_scan.py --limit 24 --seconds 10 --workers 4
출력
    results/camera_scan_<시각>.json
    results/camera_scan_<시각>.md
    report/figs/camera_scan.png
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

API = "https://openapi.its.go.kr:9443/cctvInfo"
SECRETS = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\config\secrets.local.json")
TMP = Path(r"D:\Cache\its_video\scan")
TMP.mkdir(parents=True, exist_ok=True)


def api_key():
    return str(json.loads(SECRETS.read_text(encoding="utf-8")).get("its_api_key", "")).strip()


def cameras():
    key = api_key()
    bbox = "minX=126.85&maxX=127.20&minY=37.35&maxY=37.62"
    url = f"{API}?apiKey={urllib.parse.quote(key)}&type=json&cctvType=2&getType=json&{bbox}"
    with urllib.request.urlopen(url, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data.get("response", {}).get("data", [])


def grab(cam, seconds):
    """스트림에서 짧게 받아 프레임 3장을 만든다."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in cam["cctvname"])[:40]
    mp4 = TMP / f"{safe}.mp4"
    fdir = TMP / safe
    fdir.mkdir(exist_ok=True)
    try:
        req = urllib.request.Request(cam["cctvurl"], headers={"User-Agent": "Mozilla/5.0"})
        t0 = time.time(); chunks = []; total = 0
        with urllib.request.urlopen(req, timeout=12) as r:
            while time.time() - t0 < seconds and total < 8 * 1024 * 1024:
                b = r.read(262144)
                if not b:
                    break
                chunks.append(b); total += len(b)
        mp4.write_bytes(b"".join(chunks))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", "fps=1",
                        str(fdir / "f_%02d.png")], check=False, capture_output=True, timeout=60)
        return sorted(fdir.glob("*.png"))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gate", type=int, default=60)
    args = ap.parse_args()

    from stealth_lamp_watch import OnnxDetector
    from observability import analyze, grade_advice

    cams = cameras()
    print("cameras", len(cams), flush=True)
    cams = cams[: args.limit]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        got = list(ex.map(lambda c: (c, grab(c, args.seconds)), cams))

    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    rows = []
    for cam, frames in got:
        if isinstance(frames, dict):
            rows.append({"camera": cam["cctvname"], "grade": "-", "error": frames["error"]})
            continue
        if not frames:
            rows.append({"camera": cam["cctvname"], "grade": "-", "error": "no frames"})
            continue
        r = analyze(frames, det, min_width=args.gate)
        r.update({"camera": cam["cctvname"], "advice": grade_advice(r["grade"]), "url": cam["cctvurl"]})
        rows.append(r)
        print(f"{r['camera'][:24]:26s} {r['grade']} judge={r['judgeable_ratio']:.2f} "
              f"p50={r['width_p50']:.0f} veh={r['vehicles']}", flush=True)

    ok = [r for r in rows if r.get("grade") in ("A", "B", "C")]
    ok.sort(key=lambda r: (-r["judgeable_ratio"], -r["vehicles"]))
    stamp = time.strftime("%Y%m%d_%H%M")
    out = {"scanned": len(rows), "ok": len(ok), "gate": args.gate,
           "by_grade": {g: sum(1 for r in ok if r["grade"] == g) for g in "ABC"},
           "rows": ok}
    (ROOT / "results" / f"camera_scan_{stamp}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# ITS 카메라 관측 가능성 스캔 ({stamp})", "",
          f"스캔 {len(rows)}대 · 등급 A {out['by_grade']['A']} / B {out['by_grade']['B']} / C {out['by_grade']['C']}",
          "", "| 순위 | 카메라 | 등급 | 판정가능(≥60px) | 폭 중앙 | 폭 p90 | 검출 | 초당 차량 |",
          "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ok[:30], 1):
        md.append(f"| {i} | {r['camera']} | {r['grade']} | {r['judgeable_ratio']*100:.0f}% | "
                  f"{r['width_p50']:.0f}px | {r['width_p90']:.0f}px | {r['vehicles']} | {r['vehicles_per_frame']} |")
    (ROOT / "results" / f"camera_scan_{stamp}.md").write_text("\n".join(md), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = "Malgun Gothic"
        top = ok[:20]
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
        names = [r["camera"].replace("[", "").replace("]", "")[:18] for r in top]
        vals = [r["judgeable_ratio"] * 100 for r in top]
        colors = {"A": "#3f9f5f", "B": "#d8a13a", "C": "#c0504d"}
        ax.barh(range(len(top))[::-1], vals, color=[colors[r["grade"]] for r in top])
        ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("판정 가능 차량 비율 (폭 ≥60px, %)", fontsize=9)
        ax.axvline(25, ls="--", lw=1, color="#666")
        ax.set_title(f"ITS 카메라 관측 가능성 순위 (상위 {len(top)}/{len(ok)}대, A={out['by_grade']['A']}대)", fontsize=10)
        fig.tight_layout()
        fig.savefig(ROOT / "report" / "figs" / "camera_scan.png", dpi=220)
        plt.close(fig)
    except Exception as e:
        print("figure skip", e)

    print(json.dumps({k: out[k] for k in ("scanned", "ok", "by_grade")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
