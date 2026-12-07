"""카메라별 성적표 (E57)

역할: "이 카메라를 감시에 쓸 수 있는가"를 한 장으로 판정한다.
데이터: runs_audit/*/detections.csv (검출 단위, 폭 계산 가능), runs_console/*/run/frames.csv (프레임 집계)
출력: results/cards/<camera>.json, .html

지표
  관측률 = 폭 60px 이상 차량 / 전체 차량
  점등률 = state=on / 전체
  후보율 = state=off 또는 action=CONFIRM_OFF / 전체
  등급   = A(관측률>=25%) / B(10~25%) / C(<10%)
"""
import csv
import re
import html
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
CARDS = ROOT / "results" / "cards"
MIN_W = 60


def _norm(cam):
    c = cam.replace('[', ' ').replace(']', ' ')
    c = re.sub(r'\s+', ' ', c).strip()
    return c


def _width(box):
    try:
        v = json.loads(box) if str(box).strip().startswith("[") else [float(x) for x in str(box).split("|")]
        return float(v[2]) - float(v[0])
    except Exception:
        return 0.0


def _grade(rate):
    if rate >= 0.25:
        return "A", "감시 가능"
    if rate >= 0.10:
        return "B", "제한적 감시"
    return "C", "후보 선별만"


def collect():
    stats = {}

    def slot(cam):
        return stats.setdefault(cam, {"vehicles": 0, "judged": 0, "on": 0, "cand": 0,
                                      "frames": 0, "lat": [], "runs": []})

    for d in sorted((ROOT / "runs_audit").glob("*/detections.csv")):
        with d.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                cam = _norm((row.get("camera") or "").strip())
                if not cam:
                    continue
                s = slot(cam)
                s["vehicles"] += 1
                if _width(row.get("box", "")) >= MIN_W:
                    s["judged"] += 1
                if str(row.get("state", "")).lower() == "on":
                    s["on"] += 1
                if "CONFIRM_OFF" in str(row.get("action", "")) or str(row.get("state", "")).lower() == "off":
                    s["cand"] += 1
                if d.parent.name not in s["runs"]:
                    s["runs"].append(d.parent.name)

    for d in sorted((ROOT / "runs_console").glob("*/run/frames.csv")):
        cam = _norm(d.parent.parent.name.lstrip("_").replace("_", " "))
        if not cam or 'policy' in cam or cam[0].isdigit() or re.match(r'^\\d{4}-\\d{2}-\\d{2}', cam):
            continue
        with d.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                s = slot(cam)
                s["frames"] += 1
                for k, dst in (("vehicles", "vehicles"), ("on", "on"), ("off", "cand")):
                    try:
                        s[dst] += int(float(row.get(k, 0) or 0))
                    except Exception:
                        pass
                try:
                    s["lat"].append(float(row.get("latency_ms", 0) or 0))
                except Exception:
                    pass
    return stats


def build_card(cam, s):
    total = s["vehicles"]
    judged = s["judged"]
    if s["frames"] and not s["judged"]:
        rate = None
        grade, advice = "C", "폭 정보 없음(집계만)"
    else:
        rate = (judged / total) if total else 0.0
        grade, advice = _grade(rate)
    lat = sorted(s["lat"])
    return {
        "camera": cam, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "vehicles": total, "judgeable": judged,
        "judgeable_rate": (round(rate, 3) if rate is not None else None),
        "on": s["on"], "on_rate": round(s["on"] / total, 3) if total else 0.0,
        "candidates": s["cand"], "candidate_rate": round(s["cand"] / total, 3) if total else 0.0,
        "frames": s["frames"],
        "latency_ms": round(lat[len(lat) // 2], 1) if lat else None,
        "grade": grade, "advice": advice, "runs": s["runs"][:6],
        "recommendation": {
            "A": "상시 감시 대상. 20초 샘플링으로 충분한 표본이 확보된다.",
            "B": "19~22시 집중 감시. 그 외 시간은 후보 선별만.",
            "C": "단속 근거로 사용 불가. 화각 확대 전까지 수집용.",
        }[grade],
    }


def render_html(c):
    hist = "".join(f"<li>{html.escape(r)}</li>" for r in c["runs"]) or "<li>없음</li>"
    bg = {"A": "#e8f5ec", "B": "#fff6e5", "C": "#fdeaea"}[c["grade"]]
    fg = {"A": "#1c6b39", "B": "#8a5a00", "C": "#a01b1b"}[c["grade"]]
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>{html.escape(c['camera'])} 성적표</title>
<style>
body{{font-family:'Malgun Gothic',system-ui,sans-serif;max-width:720px;margin:34px auto;padding:0 20px;color:#16202b}}
h1{{font-size:19px;margin:0 0 3px}} .sub{{color:#5b6672;font-size:11.5px;margin-bottom:18px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin:16px 0}}
.cell{{border:1px solid #dde3e9;border-radius:10px;padding:11px}}
.cell b{{display:block;font-size:21px}} .cell span{{font-size:10.5px;color:#5b6672}}
.grade{{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:12.5px;background:{bg};color:{fg}}}
.note{{margin-top:14px;padding:11px 13px;background:#f5f7fa;border-radius:10px;font-size:12px;line-height:1.6}}
ul{{font-size:11.5px;color:#5b6672;padding-left:16px}}
</style>
<h1>{html.escape(c['camera'])}</h1>
<div class="sub">성적표 · {c['generated']} · 프레임 {c['frames']} · 실행 {', '.join(c['runs'][:3]) or '-'}</div>
<span class="grade">등급 {c['grade']} · {c['advice']}</span>
<div class="grid">
<div class="cell"><b>{c['vehicles']}</b><span>검출 차량</span></div>
<div class="cell"><b>{c['judgeable']}</b><span>판정 가능(60px+)</span></div>
<div class="cell"><b>{(f"{c['judgeable_rate']*100:.0f}%" if c['judgeable_rate'] is not None else "-")}</b><span>관측률</span></div>
<div class="cell"><b>{c['on_rate']*100:.0f}%</b><span>점등률</span></div>
</div>
<div class="note">{html.escape(c['recommendation'])}<br>
지연 중앙값 {c['latency_ms'] if c['latency_ms'] is not None else '-'} ms · 소등 후보 {c['candidates']}건
({c['candidate_rate']*100:.1f}%)</div>
<ul>{hist}</ul>
</html>"""


def save(c):
    CARDS.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in c["camera"])[:60]
    (CARDS / f"{safe}.json").write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")
    p = CARDS / f"{safe}.html"
    p.write_text(render_html(c), encoding="utf-8")
    return p


def all_cards():
    return [build_card(cam, s) for cam, s in sorted(collect().items()) if s["vehicles"] or s["frames"]]


if __name__ == "__main__":
    import sys
    stats = collect()
    if len(sys.argv) > 1:
        cam = sys.argv[1]
        if cam in stats:
            card = build_card(cam, stats[cam])
            print(json.dumps(card, ensure_ascii=False, indent=2))
            print(save(card))
        else:
            print("no data")
    else:
        for c in all_cards():
            print(save(c), c["grade"], c["judgeable_rate"], c["vehicles"], c["frames"])
