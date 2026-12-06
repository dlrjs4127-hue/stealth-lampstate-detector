"""보관 기간 파기 도구 (개인정보 보호법 제21조 대응)

기본은 모의 실행(dry-run)이다. 실제 삭제는 --apply 를 붙인다.

    python src/cleanup_outputs.py                 # 무엇이 지워질지 출력
    python src/cleanup_outputs.py --apply         # 실제 삭제
    python src/cleanup_outputs.py --apply --days-review 14
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import privacy as PV

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
TARGETS = {
    "review_crops_days": ["runs_console/*/run/review/*.jpg", "runs_out/*/review/*.jpg",
                          "D:/Cache/stealth_w4/*/review/*.jpg"],
    "annotated_days": ["runs_console/*/run/annotated/*.jpg", "runs_out/*/annotated/*.jpg"],
    "clips_days": ["D:/Cache/its_video/*.mp4", "D:/Cache/its_video/scan/*.mp4"],
    "logs_days": ["runs_console/*/run/*.jsonl", "runs_out/*/*.jsonl"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--days-review", type=int, default=PV.RETENTION["review_crops_days"])
    ap.add_argument("--days-annotated", type=int, default=PV.RETENTION["annotated_days"])
    ap.add_argument("--days-clips", type=int, default=PV.RETENTION["clips_days"])
    ap.add_argument("--days-logs", type=int, default=PV.RETENTION["logs_days"])
    a = ap.parse_args()
    days = {"review_crops_days": a.days_review, "annotated_days": a.days_annotated,
            "clips_days": a.days_clips, "logs_days": a.days_logs}

    now = time.time()
    total = 0
    total_bytes = 0
    for key, patterns in TARGETS.items():
        limit = days[key] * 86400
        for pat in patterns:
            for f in ROOT.glob(pat) if not pat.startswith("D:") else Path(pat).parent.glob(Path(pat).name):
                try:
                    age = now - f.stat().st_mtime
                except OSError:
                    continue
                if age > limit:
                    total += 1
                    total_bytes += f.stat().st_size
                    if a.apply:
                        f.unlink(missing_ok=True)
                    else:
                        print(f"[dry] {f}  ({age/86400:.0f}일 경과)")
        print(f"{key}: 기준 {days[key]}일")
    print(f"{'삭제' if a.apply else '대상'} {total}개 · {total_bytes/1024/1024:.1f} MB")
    if not a.apply:
        print("실제 삭제는 --apply 를 붙여 실행하세요.")


if __name__ == "__main__":
    main()
