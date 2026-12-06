"""검토 부담 지수(review burden index) — 신원 없이 운영 우선순위를 정한다 (E39)

정의
  후보율 = (검토+보류) / 검출           ← 이 카메라에서 사람이 볼 비율
  부담지수 = 후보율 × 표본 검출수^0.5   ← 비율과 표본을 함께 반영(작은 표본 과대평가 방지)
  신뢰구간 = Wilson 95%
  야간 가중 = 1.42 (TAAS 2025: 야간 치사율 1.63% / 주간 1.15%)

주의: 이 지수는 '위반율'이 아니라 '검토 부담'과 '야간 노출'을 뜻한다. 정답률로 해석하면 안 된다.
출력: results/review_burden.json, report/review_burden.md
"""
import json
import math
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUNS = ROOT / "runs_console"
RES = ROOT / "results"
REP = ROOT / "report"
NIGHT_WEIGHT = 1.42


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    rows = []
    for run in sorted(RUNS.glob("*/run")):
        pol = run / "policy_log.jsonl"
        summ = run / "summary.json"
        if not (pol.exists() and summ.exists()):
            continue
        s = json.loads(summ.read_text(encoding="utf-8"))
        actions = {}
        for line in pol.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            a = json.loads(line)["action"]
            actions[a] = actions.get(a, 0) + 1
        veh = s.get("vehicles", 0)
        cand = actions.get("REVIEW", 0) + actions.get("HOLD", 0)
        conf = actions.get("CONFIRM_ON", 0) + actions.get("CONFIRM_OFF", 0)
        lo, hi = wilson(cand, max(1, veh))
        rate = cand / veh if veh else 0.0
        burden = rate * math.sqrt(max(1, veh)) * NIGHT_WEIGHT
        rows.append({"camera": s.get("camera"), "run": run.parent.name, "vehicles": veh,
                     "candidate": cand, "confirmed": conf,
                     "candidate_rate": round(rate, 4), "ci95": [round(lo, 3), round(hi, 3)],
                     "burden_index": round(burden, 3)})
    rows.sort(key=lambda r: -r["burden_index"])
    out = {"night_weight": NIGHT_WEIGHT, "rows": rows,
           "note": "부담지수는 후보율×표본^0.5×야간가중. 위반율·정답률이 아니다."}
    RES.joinpath("review_burden.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    md = ["# 검토 부담 지수", "",
          f"야간 가중 {NIGHT_WEIGHT} (TAAS 2025 야간/주간 치사율)", "",
          "| 순위 | 카메라 | 검출 | 후보 | 확정 | 후보율(95% CI) | 부담지수 |",
          "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        md.append(f"| {i} | {r['camera']} | {r['vehicles']} | {r['candidate']} | {r['confirmed']} | "
                  f"{r['candidate_rate']*100:.1f}% ({r['ci95'][0]*100:.0f}~{r['ci95'][1]*100:.0f}%) | "
                  f"{r['burden_index']} |")
    md.append("")
    md.append("> 부담지수는 '사람이 볼 양'과 '야간 노출'을 곱한 운영 지표다. 위반율이나 검출 정확도가 아니다.")
    REP.joinpath("review_burden.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:10]))


if __name__ == "__main__":
    main()
