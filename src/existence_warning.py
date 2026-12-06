"""존재 경고(existence warning) — 번호판 없이 '이 구간에 무등화 차량 있음'만 알린다 (E38)

왜: 번호판 판독이 불가능해도(3~5px) 위험 경고는 가능하다. 개별 차량을 식별하지 않고,
    구간·시간 단위로 '무등화 의심 차량 진입'만 알리면 개인정보 문제 없이 안전 효과를 낼 수 있다.

원리
  - 트랙 ID는 경고문에 쓰지 않는다(내부 추적용으로만).
  - 같은 구간(camera)에서 N분 창 안에 후보(REVIEW/HOLD) 또는 확정이 K건 이상이면 경고 1건 발행.
  - 경고는 '의심' 등급으로만 나가며, 확정·단속 표현을 쓰지 않는다.

출력: runs_console/<cam>/warnings.jsonl, results/existence_warning.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUNS = ROOT / "runs_console"
RES = ROOT / "results"

WINDOW = 30          # 경고 집계 창(프레임 수, 3fps 기준 약 10초)
THRESHOLD = 3        # 창 안 후보 수 임계


def main():
    out = {"window_frames": WINDOW, "threshold": THRESHOLD, "cameras": []}
    total_warn = 0
    for run in sorted(RUNS.glob("*/run")):
        pol = run / "policy_log.jsonl"
        summ = run / "summary.json"
        if not (pol.exists() and summ.exists()):
            continue
        s = json.loads(summ.read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in pol.read_text(encoding="utf-8").splitlines() if l.strip()]
        # 후보/확정을 프레임 창으로 묶는다
        buckets = defaultdict(lambda: {"candidate": 0, "confirmed": 0})
        for r in rows:
            b = buckets[int(r["frame_index"]) // WINDOW]
            if r["action"] in ("REVIEW", "HOLD"):
                b["candidate"] += 1
            elif r["action"] in ("CONFIRM_ON", "CONFIRM_OFF"):
                b["confirmed"] += 1
        warnings = []
        for b, v in sorted(buckets.items()):
            score = v["candidate"] + 2 * v["confirmed"]
            if score >= THRESHOLD:
                warnings.append({"camera": s.get("camera"), "window_start_frame": b * WINDOW,
                                 "window_end_frame": b * WINDOW + WINDOW - 1,
                                 "candidate": v["candidate"], "confirmed": v["confirmed"],
                                 "score": score,
                                 "message": f"{s.get('camera')} 구간에 무등화 의심 차량 {v['candidate']+v['confirmed']}건 관측(검토 대상, 단속 아님)"})
        (run.parent / "warnings.jsonl").write_text(
            "\n".join(json.dumps(w, ensure_ascii=False) for w in warnings), encoding="utf-8")
        total_warn += len(warnings)
        out["cameras"].append({"camera": s.get("camera"), "vehicles": s.get("vehicles"),
                               "windows": len(buckets), "warnings": len(warnings)})
        print(f"{str(s.get('camera'))[:24]:26s} windows={len(buckets):3d} warnings={len(warnings)}", flush=True)
    out["total_warnings"] = total_warn
    RES.joinpath("existence_warning.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print(json.dumps({"total_warnings": total_warn}, ensure_ascii=False))


if __name__ == "__main__":
    main()
