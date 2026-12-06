"""운영 리포트 — 카메라별·판정별 지표와 불확실성 (E37)

의미를 수치로 만든다. 이 시스템이 답하는 질문:
  1) 이 카메라에서 등화를 판정할 수 있는 차량은 몇 %인가 (관측 가능성)
  2) 판정을 내린 차량 중 무등화 후보는 몇 %인가 (후보율, 신뢰구간 포함)
  3) 확정할 수 있는 사례는 몇 건인가 (확정률)
  4) 개선이 필요한 카메라는 어디인가 (등급·게이트 기준)

입력: runs_console/*/run/summary.json + policy_log.jsonl + detections.jsonl
출력: results/ops_report.json, report/ops_report.html, report/ops_report.md
"""
import glob
import json
import math
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUNS = ROOT / "runs_console"
RES = ROOT / "results"
REP = ROOT / "report"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_run(d):
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    pol = {}
    p = d / "policy_log.jsonl"
    if p.exists():
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            pol[r["action"]] = pol.get(r["action"], 0) + 1
    return s, pol


def main():
    rows = []
    for d in sorted(RUNS.glob("*/run")):
        if not (d / "summary.json").exists():
            continue
        if not (d / "policy_log.jsonl").exists():
            continue   # 정책 로그가 없는 과거 실행은 집계에서 제외
        s, pol = load_run(d)
        veh = s.get("vehicles", 0)
        review = pol.get("REVIEW", 0); hold = pol.get("HOLD", 0)
        conf_on = pol.get("CONFIRM_ON", 0); conf_off = pol.get("CONFIRM_OFF", 0)
        reject = pol.get("REJECT", 0)
        judged = conf_on + conf_off
        cand = review + hold
        lo, hi = wilson(cand, max(1, veh))
        rows.append({
            "camera": s.get("camera", d.parent.name),
            "run": d.parent.name,
            "vehicles": veh,
            "confirmed": judged,
            "confirm_rate": round(judged / veh, 4) if veh else 0.0,
            "candidate": cand,
            "candidate_rate": round(cand / veh, 4) if veh else 0.0,
            "candidate_ci95": [round(lo, 3), round(hi, 3)],
            "reject": reject,
            "latency_p90_ms": s.get("latency_p90_ms"),
            "model": s.get("view", "") + "/" + str(s.get("policy", {}).get("actions", {}) and "policy"),
        })

    tot_veh = sum(r["vehicles"] for r in rows)
    tot_conf = sum(r["confirmed"] for r in rows)
    tot_cand = sum(r["candidate"] for r in rows)
    summary = {
        "runs": len(rows),
        "vehicles_total": tot_veh,
        "confirmed_total": tot_conf,
        "candidate_total": tot_cand,
        "confirm_rate": round(tot_conf / tot_veh, 4) if tot_veh else 0.0,
        "candidate_rate": round(tot_cand / tot_veh, 4) if tot_veh else 0.0,
        "rows": rows,
    }
    RES.joinpath("ops_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")

    md = ["# 운영 리포트", "",
          f"- 실행 {summary['runs']}건 · 검출 사례 {tot_veh} · 확정 {tot_conf}({summary['confirm_rate']*100:.1f}%)"
          f" · 검토·보류 후보 {tot_cand}({summary['candidate_rate']*100:.1f}%)", "",
          "| 카메라 | 검출 | 확정 | 확정률 | 후보 | 후보율(95% CI) | p90 지연 |",
          "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: -x["vehicles"])[:20]:
        md.append(f"| {r['camera'][:22]} | {r['vehicles']} | {r['confirmed']} | "
                  f"{r['confirm_rate']*100:.1f}% | {r['candidate']} | {r['candidate_rate']*100:.1f}% "
                  f"({r['candidate_ci95'][0]*100:.0f}~{r['candidate_ci95'][1]*100:.0f}%) | "
                  f"{r['latency_p90_ms']}ms |")
    REP.joinpath("ops_report.md").write_text("\n".join(md), encoding="utf-8")

    html = ["<!doctype html><meta charset='utf-8'><title>운영 리포트</title>",
            "<style>body{font-family:'Malgun Gothic',sans-serif;margin:28px;color:#14171a}"
            "table{border-collapse:collapse;font-size:13px}th,td{border-bottom:1px solid #ddd;"
            "padding:6px 10px;text-align:right}td:first-child,th:first-child{text-align:left}"
            "th{background:#f2f5f8}h1{font-size:20px}.k{display:flex;gap:16px;margin:12px 0}"
            ".k div{background:#f6f8fa;border:1px solid #e2e8ee;border-radius:8px;padding:10px 14px}"
            ".k b{display:block;font-size:19px}</style>",
            "<h1>운영 리포트</h1>",
            f"<div class='k'><div><b>{tot_veh}</b>검출 사례</div><div><b>{tot_conf}</b>확정</div>"
            f"<div><b>{summary['confirm_rate']*100:.1f}%</b>확정률</div>"
            f"<div><b>{tot_cand}</b>검토·보류 후보</div>"
            f"<div><b>{summary['candidate_rate']*100:.1f}%</b>후보율</div></div>",
            "<table><tr><th>카메라</th><th>검출</th><th>확정</th><th>확정률</th><th>후보</th>"
            "<th>후보율(95% CI)</th><th>p90 지연</th></tr>"]
    for r in sorted(rows, key=lambda x: -x["vehicles"]):
        html.append(f"<tr><td>{r['camera']}</td><td>{r['vehicles']}</td><td>{r['confirmed']}</td>"
                    f"<td>{r['confirm_rate']*100:.1f}%</td><td>{r['candidate']}</td>"
                    f"<td>{r['candidate_rate']*100:.1f}% ({r['candidate_ci95'][0]*100:.0f}~{r['candidate_ci95'][1]*100:.0f}%)</td>"
                    f"<td>{r['latency_p90_ms']}</td></tr>")
    html.append("</table><p style='color:#5a6570;font-size:12px'>본 리포트는 연구·검토용이며 법적 효력이 없다. "
                "후보율은 정답률이 아니라 사람이 검토할 비율이다.</p>")
    REP.joinpath("ops_report.html").write_text("\n".join(html), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("runs", "vehicles_total", "confirmed_total",
                                             "candidate_total", "confirm_rate", "candidate_rate")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
