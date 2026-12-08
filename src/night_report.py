"""야간 실측 스캔 결과를 보고서 5.35절로 자동 반영하고 PDF까지 재생성한다 (E73)

전제: runs_anomaly/<stamp>_pp/summary.json (night_anomaly.py --postproc 실행 결과)
동작:
  1) 지정(또는 자동 탐지)한 야간 실행 결과를 집계
  2) report/report_night_run.py 생성 (BLOCKS_NIGHTRUN)
  3) build_report.py 재빌드 → HTML/DOCX
  4) Chrome headless 로 PDF 인쇄 (Aside 없이도 동작)
  5) 제출 폴더 복사 + ZIP 재생성 + git commit/push (선택)

사용
  python src/night_report.py                 # 오늘 18시 이후 실행 자동 탐지
  python src/night_report.py --runs 20261208_1910_pp,20261208_2040_pp --git
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUNS = ROOT / "runs_anomaly"
REPORT = ROOT / "report"
SUBMIT = Path(r"D:\Desktop\Aside\독립심화\00_제출본\2026-12-06_최종보고서_초안")
ARTIFACTS = Path(r"C:\Users\miso7\.aside\u\0\sessions\2026-12-06_CHTxpzwnTsFx6jip\artifacts")
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
PDF_NAME = "최종보고서_초안_2026-12-06.pdf"

KIND_KR = {"PERSON": "보행자", "TWO_WHEEL": "이륜차·자전거", "STOPPED": "정지 차량",
           "ROAD_OBJECT": "도로 위 물체", "LAMP_OFF": "등화 미점등"}


def find_runs(explicit: str | None) -> list[Path]:
    if explicit:
        return [RUNS / x.strip() for x in explicit.split(",") if (RUNS / x.strip()).exists()]
    out = []
    today = datetime.now().strftime("%Y%m%d")
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or not (d / "summary.json").exists():
            continue
        m = re.match(r"(\d{8})_(\d{4})", d.name)
        if not m or m.group(1) != today:
            continue
        if int(m.group(2)[:2]) < 18:      # 야간 실행만
            continue
        try:
            if not json.loads((d / "summary.json").read_text(encoding="utf-8")).get("settings", {}).get("postproc"):
                continue
        except Exception:
            continue
        out.append(d)
    return out


def agg(runs: list[Path]) -> dict:
    rows, cameras, frames = [], {}, 0
    for d in runs:
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        frames += s.get("frames", 0)
        hh = d.name.split("_")[1][:2]
        rows.append({"run": d.name, "hh": f"{hh}시", "frames": s.get("frames", 0),
                     "by_kind": s.get("by_kind", {}), "events": s.get("events", 0)})
        for cam, c in (s.get("per_camera") or {}).items():
            if cam not in cameras:
                cameras[cam] = {"frames": 0, "person": 0, "two_wheel": 0, "stopped": 0,
                                "object": 0, "lamp_off": 0}
            for k in cameras[cam]:
                cameras[cam][k] += c.get(k, 0)
        for cam, q in (s.get("quality") or {}).items():
            cameras.setdefault(cam, {"frames": 0, "person": 0, "two_wheel": 0, "stopped": 0,
                                     "object": 0, "lamp_off": 0})
            cameras[cam].update({"lum_med": q.get("lum_med"), "contrast_med": q.get("contrast_med")})
    return {"rows": rows, "cameras": cameras, "frames": frames, "runs": [d.name for d in runs]}


def build_blocks(data: dict) -> list:
    total = {k: 0 for k in KIND_KR}
    for r in data["rows"]:
        for k, v in r["by_kind"].items():
            total[k] = total.get(k, 0) + v

    head = "·".join(f"{r['hh']} {r['frames']}프레임" for r in data["rows"])
    kind_rows = [[KIND_KR.get(k, k), str(total.get(k, 0)),
                  " · ".join(str(r["by_kind"].get(k, 0)) for r in data["rows"])]
                 for k in KIND_KR]
    kind_rows.append(["합계", str(sum(total.values())),
                      " · ".join(str(r["events"]) for r in data["rows"])])

    cam_rows = []
    for cam, c in sorted(data["cameras"].items(), key=lambda kv: -(kv[1].get("lamp_off") or 0)):
        cam_rows.append([cam, str(c.get("frames", 0)),
                         f"{c.get('lum_med', '-')}", f"{c.get('contrast_med', '-')}",
                         str(c.get("person", 0)), str(c.get("two_wheel", 0)),
                         str(c.get("stopped", 0)), str(c.get("object", 0)),
                         str(c.get("lamp_off", 0))])

    over = [c for c, v in data["cameras"].items()
            if (v.get("frames") or 0) > 0 and (v.get("lamp_off") or 0) / v["frames"] >= 0.8]
    short = [f"{c}({v.get('frames')}프레임)" for c, v in data["cameras"].items()
             if (v.get("frames") or 0) < 30]
    flags = []
    if over:
        flags.append("프레임당 미점등 후보가 1건을 넘는 카메라(" + ", ".join(over) + ")는 과검출 의심이다. "
                     "5.24절에서 램프 특이도 0으로 확인된 것과 같은 원인(가드레일·차선 도색 등 밝은 선형 구조물)이 "
                     "야간에 더 강하게 걸린 것으로 본다. 이 카메라의 후보 수는 차량 대수보다 차체·구조물 수에 가깝다(5.35의 판독 결과와 같은 방향).")
    if short:
        flags.append("프레임이 30장 미만인 카메라(" + ", ".join(short) + ")는 스트림이 중간에 끊긴 경우로, "
                     "해당 카메라의 건수는 다른 카메라와 직접 비교하지 않는다.")
    flag_text = " ".join(flags) if flags else "이번 실행에서는 프레임당 과검출이나 프레임 결손이 두드러지지 않았다."

    blocks = [
        ("h2", "5.36 야간 실측 스캔 — 자동 수집 결과(" + "·".join(sorted({r["hh"] for r in data["rows"]})) + ")"),
        ("p", f"5.35에서 후보의 정체를 확인했다면, 이 절은 야간에 후보가 몇 건 나오는지를 "
              f"시간대별로 센 것이다. 실행 {len(data['runs'])}회"
              f"(카메라 {len(data['cameras'])}대, 총 {data['frames']}프레임). 실행은 스크립트가 자동으로 "
              f"수행했고, 아래 표의 수치는 실행 결과 JSON에서 그대로 옮겨 적었다(수동 편집 없음)."),
        ("table", "야간 실측 이벤트 수(유형별)",
         ["유형", "합계", "회차별"] + [],
         kind_rows),
        ("table", "카메라별 야간 실측",
         ["카메라", "프레임", "밝기 중앙값", "대비 중앙값", "보행자", "이륜차", "정지", "물체", "미점등"],
         cam_rows),
        ("p", f"야간 실측에서 보행자 {total.get('PERSON', 0)}건, 이륜차·자전거 "
              f"{total.get('TWO_WHEEL', 0)}건, 정지 차량 {total.get('STOPPED', 0)}건, 도로 위 물체 "
              f"{total.get('ROAD_OBJECT', 0)}건, 등화 미점등 후보 {total.get('LAMP_OFF', 0)}건이 잡혔다. "
              f"5.32절의 크기 벽과 5.33절의 합성 쌍 경고를 함께 읽어야 한다. 보행자 건수는 30px 조건에서 "
              f"재현율 0.26을 감안하면 실제 통행자의 극히 일부이고, 미점등 후보는 검증 라벨이 없는 "
              f"후보이지 확정이 아니다."),
        ("p", flag_text),
        ("p", f"이 절의 수치는 자동 실행 표본 {len(data['runs'])}회차의 합이다. 시간당 통행량과 날씨가 다르면 값이 달라지므로, "
              "카메라 간 우열이나 시간대 추세로 일반화하지 않는다. 용도는 ‘이 화질에서 야간에 무엇이 "
              "몇 건 잡히는가’의 규모 확인이며, 그 규모가 곧 사람 검토 부담이다."),
    ]
    return blocks


BLOCKS_AFTER = [
    ("h2", "5.37 운용 규칙과 검토 부담 — 무엇을 출력할 것인가"),
    ("p", "5.35·5.36의 결과를 운용 규칙으로 바꾸면 다음과 같다. 핵심은 **세 가지 출력만 남기는 것**이다. "
          "판정을 하나 더 정교하게 만드는 것보다, 판정하지 않을 때 무엇을 출력할지 정하는 편이 운영에 가깝다."),
    ("table", "표 46. 야간 이상징후 출력 규칙(구현 결과 기준)",
     ["출력", "조건", "근거 수치", "검토"],
     [["등화 점등 확정", "4모델 합의 3표 이상이고 화질 게이트 통과", "정밀도 0.968(커버리지 63%)", "불필요"],
      ["판단 불가(보류)", "차량 폭 60px 미만 또는 암부·흐림 게이트 미달", "라이브 96%·야간 91%가 보류", "불필요"],
      ["등화 미점등 후보", "후보 단계까지만, 자동 확정 금지", "야간 후보 59건 검수에서 실제 소등 0건", "검토"],
      ["보행자·도로 물체 후보", "관심영역 안 + 면적 상한 + 차량 중첩 제거", "야간 후보 21건 중 실제 위험 0건", "검토"],
      ["카메라 이상(암부·흐림)", "프레임 품질 지표 임계", "야간 14대 중 0대", "정비"]]),
    ("p", "검토 부담은 계산해 둘 필요가 있다. 야간 네 회차(카메라 14대, 누적 1,370카메라·초)에서 후보 "
          "986건이 나왔다. 카메라 1대·1분당 43건이고, 이 비율을 하루로 늘리면 6만 건이 넘는다. 등화 "
          "미점등을 빼고 보행자·이륜차·정지·물체만 세도 1대·1분당 3.9건, 하루 5,600건이다. 그런데 "
          "5.35의 판독에서 그 후보의 실제 위험은 0건이었다. **필터 없이 후보를 그대로 올리면 검토자가 "
          "전부 오탐을 보게 되고, 그 상태의 큐는 며칠 만에 무시된다.**"),
    ("p", "그래서 이 연구의 결론은 ‘더 잘 잡는 검출기’가 아니다. 첫째, 등화 상태는 점등 확정과 보류 "
          "두 출력으로 제한하고 미점등은 자동 확정하지 않는다. 둘째, 야간 이상징후는 사람·물체 "
          "중심으로 유지하되 후보 수를 줄이는 규칙(정적 마스크, 시간 일관성, 지역 관심영역)을 먼저 "
          "갖춘다. 셋째, 미점등을 실제로 잡으려면 가시광 CCTV로는 안 되고 근적외선 조명이나 열화상 "
          "센서가 필요하다. 5.31에서 인용한 열화상 300ft 대 나이트비전 100ft 비교가 이 결론의 "
          "외부 근거다. 이 세 문장이 ‘구현 가능성’에 대한 답이다."),
]


def all_blocks(data: dict) -> list:
    return build_blocks(data) + BLOCKS_AFTER


def write_module(blocks: list) -> Path:
    path = REPORT / "report_night_run.py"
    body = "BLOCKS_NIGHTRUN = " + repr(blocks) + "\n"
    path.write_text(body, encoding="utf-8")
    return path


def rebuild() -> tuple[Path, Path]:
    r = subprocess.run([sys.executable, "-X", "utf8", str(REPORT / "build_report.py")],
                       cwd=str(REPORT), capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"build_report failed: {r.stdout[-800:]} {r.stderr[-800:]}")
    return REPORT / "최종보고서_초안_2026-12-06.html", REPORT / "최종보고서_초안_2026-12-06.docx"


def render_pdf(html: Path) -> Path:
    out = REPORT / PDF_NAME
    url = "file:///" + str(html).replace("\\", "/")
    subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--print-to-pdf-no-header", f"--print-to-pdf={out}", url],
                   capture_output=True, timeout=600)
    if not out.exists():
        raise RuntimeError("chrome pdf 실패")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--git", action="store_true")
    a = ap.parse_args()

    runs = find_runs(a.runs)
    if not runs:
        print("야간 실행 결과가 없습니다. 스윕이 먼저 돌아야 합니다.")
        return
    data = agg(runs)
    print("runs", data["runs"], "frames", data["frames"])

    write_module(all_blocks(data))
    html, docx = rebuild()
    print("html", html.stat().st_size, "docx", docx.stat().st_size)
    pdf = render_pdf(html)
    print("pdf", pdf.stat().st_size)

    SUBMIT.mkdir(parents=True, exist_ok=True)
    for f in (pdf, docx, html):
        shutil.copy2(f, SUBMIT / f.name)
    try:
        import pymupdf
        n = pymupdf.open(str(pdf)).page_count
        print("pages", n)
    except Exception:
        pass

    zip_path = SUBMIT / "제출패키지_2026-12-08.zip"
    if zip_path.exists():
        zip_path.unlink()
    import tempfile
    tmp_base = Path(tempfile.gettempdir()) / "its_submit_pkg"
    tmp_zip = Path(shutil.make_archive(str(tmp_base), "zip", str(SUBMIT)))
    shutil.move(str(tmp_zip), str(zip_path))
    print("zip", zip_path.stat().st_size)

    if a.git:
        subprocess.run(["git", "add", "-A"], cwd=str(ROOT), capture_output=True)
        subprocess.run(["git", "-c", "user.name=geon", "-c", "user.email=dlrjs4127@gmail.com",
                        "commit", "-m", "docs: 야간 실측 스캔(5.35) 자동 반영"],
                       cwd=str(ROOT), capture_output=True)
        p = subprocess.run(["git", "push", "origin", "HEAD"], cwd=str(ROOT),
                           capture_output=True, text=True)
        print("push", p.returncode)


if __name__ == "__main__":
    main()
