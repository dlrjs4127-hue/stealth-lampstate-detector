"""우선순위(위험도) 점수 (E60)

문제: 후보가 수백 건이면 사람이 무엇부터 볼지 알 수 없다.
해결: 카메라 등급, 판정 가능 크기, 모델 합의, 시간대를 합쳐 0~100 위험도로 정렬한다.

점수 구성(가중치)
  크기(35): 차량 폭 40~140px 선형
  합의(30): 5개 모델 중 점등 표 수 (반대일수록 위험 = 미점등 후보)
  카메라(20): 성적표 등급 A 20 / B 12 / C 6
  시간대(15): 22시~04시 15 / 19~22시 10 / 그 외 4

출력: results/priority_queue.csv  (내림차순)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"
RUN = ROOT / "runs_audit" / "20261206_2221"

GRADE = {"A": 20, "B": 12, "C": 6}
HOUR = {22: 15, 23: 15, 0: 15, 1: 15, 2: 15, 3: 15, 4: 15, 19: 10, 20: 10, 21: 10}


def score(width, votes_on, votes_total, grade, hour):
    w = max(0.0, min(1.0, (float(width) - 40) / 100.0))
    agree = 1.0 - (votes_on / max(1, votes_total))     # 점등 표가 적을수록 위험
    s = 35 * w + 30 * agree + GRADE.get(grade, 6) + HOUR.get(int(hour), 4)
    return round(s, 1)


def main():
    votes = {}
    p = RES / "consensus_votes.csv"
    if p.exists():
        with p.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                votes[str(r["idx"])] = (int(r["votes_on"]), int(r["votes_total"]))
    rows = []
    with (RUN / "detections.csv").open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            idx = str(r.get("idx"))
            w = r.get("width") or 0
            if not w:
                try:
                    b = json.loads(r["box"])
                    w = b[2] - b[0]
                except Exception:
                    w = 0
            v_on, v_tot = votes.get(idx, (0, 5))
            s = score(w, v_on, v_tot, "C", 22)
            rows.append({"idx": idx, "camera": r.get("camera"), "width": w,
                         "votes_on": v_on, "votes_total": v_tot, "risk": s,
                         "crop": r.get("crop")})
    rows.sort(key=lambda x: -x["risk"])
    with (RES / "priority_queue.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    top = rows[:10]
    print(json.dumps({"n": len(rows), "top": [{k: t[k] for k in ("idx", "camera", "width", "risk")}
                                              for t in top]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
