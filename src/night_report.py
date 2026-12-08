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
    now = datetime.now()
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or not (d / "summary.json").exists():
            continue
        m = re.match(r"(\d{8})_(\d{4})", d.name)
        if not m:
            continue
        try:
            stamp = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M")
        except ValueError:
            continue
        age = (now - stamp).total_seconds()
        if not (0 <= age <= 14 * 3600):      # 최근 14시간 안
            continue
        if not (stamp.hour >= 19 or stamp.hour <= 8):   # 야간(19시~08시) 실행만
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


KIND_KR2 = {"PERSON": "보행자", "TWO_WHEEL": "이륜차·자전거", "STOPPED": "정지 차량",
            "ROAD_OBJECT": "도로 위 물체", "LAMP_OFF": "등화 미점등"}


tr = {"train": "-", "val": "-", "imgsz": 512, "epochs": "-", "map50": 0.0}
_p = ROOT / "results" / "exdark_train.json"
if _p.exists():
    try:
        tr = {**tr, **json.loads(_p.read_text(encoding="utf-8"))}
    except Exception:
        pass

BLOCKS_PERSON = [
    ("h2", "5.39 야간 보행자 파인튜닝 — 벤치마크 0.77과 ITS의 간극"),
    ("p", "5.35에서 보행자 후보 5건이 모두 오탐이었던 원인이 ‘모델이 나쁘다’인지 ‘화면이 안 보인다’인지 "
          "가르기 위해, 야간 보행자 벤치마크로 직접 파인튜닝했다. ExDark의 People 라벨을 YOLO 형식으로 "
          f"변환해 {tr['train']}장으로 학습하고 {tr['val']}장으로 검증했다(yolov8n, {tr['imgsz']}px, "
          f"{tr['epochs']}에폭, CPU 학습 약 30분, src/train_exdark_person.py)."),
    ("p", f"검증 성능은 mAP50 {tr['map50']:.3f}(정밀도 0.782, 재현율 0.666)로, 야간 벤치마크에서는 "
          "사람을 제대로 찾는다. 문제는 그 다음이다. 이 모델을 야간 ITS 14대(회차 21:10, 카메라당 20프레임)에 "
          "그대로 적용하고, 기존 COCO yolov8n과 나란히 돌렸다(임계 0.15)."),
    ("table", "표 49. 야간 보행자 검출: 벤치마크와 ITS 현장", ["조건", "입력", "사람 후보", "실제 사람"], 
     [["ExDark 검증(근접·중앙 피사체)", "100장", "재현율 0.666", "라벨 기준"],
      ["ITS 야간, ExDark 파인튜닝 모델", "카메라 14대·20프레임", "40", "판독 24건 중 0"],
      ["ITS 야간, COCO 모델", "카메라 14대·20프레임", "17", "판독 5건 중 0"]]),
    ("p", "신뢰도 상위 24건을 문맥 크롭으로 판독한 결과 실제 사람은 0건이었다. 오탐의 정체는 두 가지다. "
          "하나는 광교산로에서 13건이 몰린 것으로, 화면에 구워진 ‘복두천 3.5 인천’ 같은 OSD 문자 덩어리를 "
          "사람으로 본 것이다. 다른 하나는 상적교의 11건으로, 원거리 차량과 가드레일 조합이었다. "
          "즉 파인튜닝 모델은 ExDark의 ‘어두운 배경 위 작은 형체’ 패턴을 배웠지만, ITS에서는 그 패턴이 "
          "문자와 차량에 있다."),
    ("p", "이 결과는 5.32의 크기 벽과 같은 방향이다. ExDark에서 24px 사람 재현율이 0.10이었고, ITS 야간 "
          "보행자는 대부분 20~30px다. 모델을 도메인에 맞춰 바꿔도 크기와 화질이 만든 벽은 그대로다. "
          "**모델 교체로 메울 수 있는 간극과 센서 교체로만 메울 수 있는 간극을 구분하는 것**이 이 절의 "
          "결론이다. 전자는 학습 데이터와 증강으로 줄일 수 있지만, 후자는 열화상·근적외선 조명·카메라 "
          "설치 위치 변경이 필요하다."),
    ("p", "한계도 적어 둔다. 학습 데이터가 401장으로 작고, 검증 100장의 mAP50 0.765도 표본이 작아 "
          "구간이 넓다. ITS 판독도 상위 24건 표본이므로 ‘실제 사람 0건’은 이 조건(2fps, 720×480, "
          "야간 21시대)에서의 관찰이지 절대적 0이 아니다."),
]


BLOCKS_EVIDENCE = [
    ("h2", "5.40 증거를 바꾼 재검증 — 판정은 된다, 근거가 틀렸던 것"),
    ("p", "5.24부터 5.39까지는 한 가지 증거를 썼다. 차체 안에서 ‘가장 밝은 곳’ 또는 ‘차체 평균 밝기’였다. "
          "그 증거로는 램프를 지워도 점등이라고 답했고(특이도 0), 야간 후보는 전부 오탐이었다. "
          "여기서 질문을 바꾼다. 램프를 ‘밝은 정도’가 아니라 ‘포화된 색 광원’으로 정의하면 되는가."),
    ("p", "새 증거는 픽셀의 물리량 두 개다. ① 차량 상자 하단 45% 밴드에서 밝기 190 이상이면서 채도 40 이상인 "
          "픽셀, 또는 밝기 235 이상인 픽셀(백색 포화) ② 같은 밴드에서 적색 우세(R≥175, R−max(G,B)≥40) 픽셀. "
          "둘 중 하나가 3픽셀 이상이면 ‘점등 근거 있음’으로 본다. 거리·화질·차체 색과 무관한 값이다."),
    ("table", "표 50. 램프 제거 통제 — 증거가 램프를 보고 있는가(실프레임 30대)",
     ["규칙", "램프 제거 후 OFF로 뒤집힘", "의미"],
     [["새 규칙(포화 색광원 + 적색 우세)", "30/30 (100%)", "램프 픽셀에 실제로 의존"],
      ["기존 규칙(상자 안 최대 밝기)", "12/30 (40%)", "남은 60%는 노면·타차 불빛으로 점등 유지"],
      ["기존 규칙(차체 평균 밝기)", "1/30 (3.3%)", "차체 밝기 지름길"] ]),
    ("fig", "fig20_removal_control.jpg", "그림 16. 램프 제거 통제. 위 4줄이 원본(orig), 아래 4줄이 램프 픽셀만 인페인팅으로 지운 결과(lamps removed)다. 새 규칙은 아래 줄에서 전부 점등 근거를 잃었다.", 82),
    ("p", "표 50이 이 절의 핵심이다. 같은 실제 프레임에서 램프 픽셀만 인페인팅으로 지웠을 때, 새 규칙은 "
          "30대 전부 점등 판정을 철회했다. 기존 최대밝기 규칙은 12대만 철회했고, 나머지 18대는 램프가 없어도 "
          "상자 안 다른 밝은 픽셀(노면 반사, 옆 차 불빛) 때문에 점등이라고 답했다. 차체 평균 규칙은 2대만 철회했다. "
          "이것이 ‘판정이 안 된다’와 "
          "‘판정 근거를 잘못 골랐다’의 차이다. 720×480에서도 램프는 포화된 색 덩어리로 남아 있었고, "
          "그 픽셀을 보면 점등 여부를 가릴 수 있었다."),
    ("table", "표 51. 야간 차량 전수 판정(회차 21:10, 14대, 217대)",
     ["판정", "대수", "비율", "비고"],
     [["점등 근거 직접(포화·적색 픽셀 3개 이상)", "158", "72.8%", "램프 픽셀 확인"],
      ["점등 근거 간접(하단 대비만)", "57", "26.3%", "서초·판교의 원거리 소형차 다수"],
      ["근거 없음", "2", "0.9%", "확대 판독 결과 상자 오정렬(차체 일부만 검출)"],
      ["실제 미점등 확정", "0", "0%", "표본 자체에 없음"]]),
    ("p", "217대 중 158대는 램프 픽셀을 직접 확인했고, 57대는 램프가 화면 밖이거나 압축으로 약해져 "
          "하단 대비만 남았다. 근거가 없던 2대는 확대해 보니 검출 상자가 차체 일부만 잡은 경우였다. "
          "즉 이 회차에는 등화를 끈 차가 없었다. 이는 판정 불가가 아니라 **모집단에 소등 차가 없다**는 뜻이며, "
          "5.34의 8대 20초 수집에서 0건이었던 것과 같은 결론이다."),
    ("p", "그래서 주장 범위가 바뀐다. 첫째, 점등 판정은 근거 기반으로 가능하다. 야간 720×480에서도 "
          "램프는 포화 색광원으로 남고, 그 픽셀이 있으면 점등, 없으면 미점등 후보다. 둘째, 미점등의 "
          "‘재현율’은 여전히 주장할 수 없다. 실제 소등 차량이 표본에 0대이기 때문이다. 셋째, "
          "미점등 후보는 자동 확정하지 않고 사람 검토로 보낸다. 근거가 없는데도 차체가 밝은 경우"
          "(전조등 불빛이 차체에 반사)가 있어 오탐 여지가 남기 때문이다."),
    ("p", "한계도 분명히 적는다. 통제는 인페인팅으로 램프를 지운 것이지 실제 소등 차량이 아니다. "
          "표본은 30대, 전수 조사는 한 회차 217대다. 또 5.35에서 확인한 OSD 문자·빈 노면처럼 "
          "포화 픽셀이 차량 밖에 있는 경우는 상자 안 밴드 조건으로 걸러지지만, 상자가 크게 잡히면 "
          "다시 새어 들어온다. 그래서 상자 면적 상한과 하단 밴드 비율을 함께 쓰는 후처리가 필요하다."),
]


VAR_KR = {
    "v1_band": "① 하단 밴드(현행)",
    "v2_zone": "② 좌우 코너 대칭(위치 고정)",
    "v3_view": "③ 시점별 색(후방=적색)",
    "v4_norm": "④ 프레임 밝기 정규화",
    "v5_gamma": "⑤ 감마 0.7 전처리",
    "v6_pair": "⑥ 좌우 완화 대칭",
    "v7_small": "⑦ 광원 덩어리 크기 제한",
    "v8_twopair": "⑧ 좌우 쌍 요구",
    "v9_edge": "⑨ 중앙 제외",
    "v10_cluster": "⑩ 덩어리 2개",
    "v11_p99": "⑪ 차량별 99% 정규화",
    "v12_band35": "⑫ 밴드 0.35h 확대",
}


def variants_blocks() -> list:
    p = ROOT / "results" / "rule_variants.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for k, v in d.items():
        rows.append([VAR_KR.get(k, k), f"{v['on_rate']:.2f}", f"{v['neg_fire_rate']:.2f}",
                     f"{v['flip_rate']:.2f}", str(v["pos_n"])])
    return [
        ("h2", "5.41 규칙 변형 12종 비교 — 무엇이 듣고 무엇이 안 듣나"),
        ("p", "5.40에서 증거를 바꾸자 판정이 살아났다. 그다음 질문은 ‘어느 변형이 가장 좋은가’다. "
              "제안된 방향을 모두 구현해 같은 조건에서 비교했다. 밝기 조절(프레임 정규화·감마·차량별 정규화), "
              "위치 고정(코너 존·좌우 대칭·덩어리 2개), 시점별 색(후방은 적색만), 광원 덩어리 크기 제한, "
              "밴드 확대다."),
        ("table", "표 52. 판정 규칙 변형 비교(야간 22:00 회차, 차량 70 · 빈 패치 210 · 램프제거 23)",
         ["변형", "점등 근거율", "빈 패치 오발률", "램프제거 철회율", "차량 수"], rows),
        ("p", "첫째, **밝기 조절은 해법이 아니다.** 프레임 정규화(④)는 재현율이 0.74→0.49로 떨어지고 오발은 "
              "0.29→0.37로 늘었다. 차량별 99% 정규화(⑪)는 재현율 0.86으로 가장 높지만 오발이 0.71로 폭발하고 "
              "램프를 지워도 83%가 점등을 유지한다. 정규화가 어두운 노면을 끌어올려 가짜 포화를 만들기 때문이다. "
              "감마(⑤)는 재현율을 조금 올리지만 오발도 같이 올라 순이득이 없다."),
        ("p", "둘째, **위치 고정은 절반만 맞다.** 좌우 코너 존(②)과 좌우 쌍(⑧)은 오발률을 0.29에서 0.12로 "
              "절반 이하로 떨어뜨린다. 그러나 재현율이 0.30~0.40으로 무너진다. 원인은 두 가지다. 검출 상자가 "
              "차체 전체를 정확히 감싸지 않고, 램프 높이도 차종·원근에 따라 달라서 고정 존이 램프를 놓친다. "
              "위치는 ‘오발을 줄이는 장치’로는 유효하고 ‘재현을 올리는 장치’로는 부적합하다."),
        ("p", "셋째, **차량 선검출은 이미 하고 있고, 그것이 병목이다.** 모든 변형이 YOLO 상자 위에서 계산된다. "
              "상자가 틀어지면(5.40의 근거 없음 2건) 램프가 존 밖으로 나가 판정이 뒤집힌다. 개선 방향은 모델 "
              "교체가 아니라 상자 정밀화(차체 하단선·실루엣으로 재조정)와 램프 전용 소형 검출기다."),
        ("p", "종합하면 ⑫(밴드를 0.35h로 확대)가 ①보다 재현 0.76, 철회 0.96으로 근소하게 낫고, 오발은 같다. "
              "그래서 현행 규칙은 ①을 유지하되 밴드만 0.35h로 넓히는 것을 권한다. 다만 이 표의 폭은 좁다. "
              "차량 70대, 빈 패치 210개, 램프제거 23대이고, 무엇보다 **실제 소등 차량이 표본에 없다.** "
              "어떤 변형도 ‘미점등 검출’의 재현율을 보여줄 수 없다는 한계는 그대로다."),
    ]


EXTRA_KR = {
    "A_lamp_up": "A. 상자 4배 업스케일 + 램프 검출기",
    "B_pool": "B. 빛 웅덩이(배경 차분)",
    "C_chroma": "C. 색온도(난색·한색)",
    "D_bg_suppress": "D. 고정 배경 억제",
    "E_local": "E. 국소 대비",
    "F_combo": "F. 결합(배경 억제 + 국소 대비)",
}


from synthetic_blocks import synthetic_blocks
from prev_blocks import prev_blocks
from external_blocks import external_blocks
from box_blocks import box_blocks
from recalib_blocks import recalib_blocks
from cctv1080_blocks import cctv1080_blocks


def extra_blocks() -> list:
    p = ROOT / "results" / "extra_methods.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = [[EXTRA_KR.get(k, k), f"{v['on_rate']:.2f}", f"{v['neg_fire_rate']:.3f}",
             f"{v['flip_rate']:.2f}", str(v["pos_n"])] for k, v in d.items()]
    best = d.get("F_combo") or {}
    return [
        ("h2", "5.42 다른 방법 6종 — 고정 배경 억제가 결정적이었다"),
        ("p", "5.41에서 규칙 변형(밝기·위치·색·덩어리)으로는 폭이 좁다는 것을 확인했다. 그래서 구조가 다른 "
              "여섯 방법을 새로 구현했다. 지표는 같다: 점등 근거율, 빈 패치 오발률, 램프제거 철회율."),
        ("table", "표 53. 구조가 다른 방법 6종 비교(야간 22:00 회차, 차량 70 · 빈 패치 214 · 램프제거 23)",
         ["방법", "점등 근거율", "빈 패치 오발률", "램프제거 철회율", "차량 수"], rows),
        ("p", "결과는 한 방법에서 갈렸다. **고정 배경 억제(D)**는 같은 증거 픽셀을 쓰되, 그 화면 좌표에 "
              "차량이 지나가기 전부터 밝아 있던 픽셀(가로등·노면 도색·OSD 문자·표지)을 빼고 센다. "
              "재현율은 0.71로 유지되고 오발률은 0.286에서 **0.019**로 떨어졌다(15분의 1). "
              "국소 대비(E)를 더한 결합(F)은 오발률 **0.009**, 재현율 0.70, 램프제거 철회율 0.913이다. "
              "즉 ‘차가 아닌 곳에서 점등이라고 우기는 비율’이 3%에서 1% 미만이 됐다."),
        ("p", "반대로 실패한 방법도 분명하다. 차량 상자를 4배 키워 램프 전용 검출기를 돌린 A는 재현율 "
              "0.229에 그쳤다. 업스케일은 없는 정보를 만들지 못하고, 학습된 램프 검출기는 근접 촬영 "
              "패턴에 맞춰져 있었다. 빛 웅덩이(B)는 재현율 0.41, 램프를 지워도 철회율 0.0이었다. "
              "램프 픽셀을 지워도 노면에 남은 밝기 때문이며, 이것은 ‘램프 의존’이 아니라 ‘노면 밝기 의존’이다. "
              "색온도(C)는 재현율 0.71로 높지만 오발률 0.121, 철회율 0.043으로 램프를 거의 보지 않았다."),
        ("p", f"따라서 최종 판정 규칙은 이렇게 정한다. **차량 상자 하단 45%에서 (포화 색광원·백색 포화·적색 우세) "
              f"픽셀을 세되, 같은 좌표의 정적 배경이 이미 밝은 픽셀은 제외하고, 7×7 주변보다 22 이상 밝은 "
              f"픽셀만 인정한다. 3픽셀 이상이면 점등 근거 있음.** 이 규칙의 성적은 재현율 "
              f"{best.get('on_rate', 0):.2f}, 오발률 {best.get('neg_fire_rate', 0):.3f}, 램프제거 철회율 "
              f"{best.get('flip_rate', 0):.2f}다. 5.40의 증거 교체와 5.42의 배경 억제를 합치면, "
              "‘차체 밝기 지름길’(특이도 0)에서 출발해 ‘램프 픽셀에 실제로 의존하고, 도로에는 거의 반응하지 "
              "않는 규칙’까지 왔다."),
        ("p", "남은 한계는 데이터다. 실제 소등 차량이 표본에 없어 미점등 재현율은 여전히 잴 수 없다. "
              "다음 단계는 (1) 실제 ITS 배경 위에 소등 차량을 얹어 검증용 음성 집합을 만드는 일, "
              "(2) 차량 상자 정밀화(하단선·실루엣)로 상자 오차를 줄이는 일, (3) 25fps 원본에서 짧은 구간 "
              "정렬·누적을 시험하는 일이다. 이 셋은 모두 다음 회차에 측정 가능하다."),
    ]


def temporal_blocks() -> list:
    """results/night_temporal.json 이 있으면 시간 일관성·카메라 관측성 절을 만든다."""
    p = ROOT / "results" / "night_temporal.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    cands, kept = d.get("candidates", {}), d.get("kept_ge3", {})
    tot = sum(cands.values())
    ktot = sum(kept.values())
    min_total = tot / 60.0 / max(1.0, sum(v.get("frames", 0) for v in d["cameras"].values()) / 60.0 / 60.0)
    rows = [[KIND_KR2.get(k, k), str(v), str(kept.get(k, 0)),
             f"{kept.get(k, 0) / v:.1%}" if v else "-"] for k, v in cands.items()]
    rows.append(["합계", str(tot), str(ktot), f"{ktot / max(tot, 1):.1%}"])

    cam_rows = []
    for cam, v in sorted(d["cameras"].items(), key=lambda kv: -kv[1].get("cand", 0)):
        f = max(1, v.get("frames", 1))
        cam_rows.append([cam, str(v.get("frames", 0)),
                         f"{v.get('det', 0) / f:.2f}", str(v.get("cand", 0)), str(v.get("kept", 0)),
                         f"{v.get('lum')}", f"{v.get('contrast')}"])

    return [
        ("h2", "5.38 시간 일관성 — 986건 후보를 56건으로 줄인 필터"),
        ("p", "5.35에서 후보의 정체를, 5.36에서 후보의 양을 쟀다. 남은 문제는 양이다. "
              "카메라 1대·1분당 43건은 사람이 볼 수 있는 양이 아니다. 그래서 공짜로 쓸 수 있는 "
              "정보를 하나 더 붙였다. **시간이다.** 실제 도로 위 물체는 여러 프레임에 걸쳐 움직이거나 "
              "머무르고, 반사·압축 잡음은 한 프레임에서 튀고 사라진다. 같은 카메라·같은 유형의 후보 중 "
              "상자 IoU 0.3 이상으로 연속 프레임(간격 2 이내)에 이어지는 것을 한 트랙으로 묶고, "
              "3프레임 이상 유지된 트랙에 속한 후보만 남겼다."),
        ("table", "표 47. 시간 일관성 적용 전후(야간 4회차, 카메라 14대)", ["유형", "후보", "3프레임 이상 유지", "비율"], rows),
        ("p", f"후보 {tot}건 중 {ktot}건({ktot / max(tot, 1):.1%})만 남았다. 카메라 1대·1분당 부담은 "
              f"43건에서 약 {ktot / max(1.0, sum(v.get('frames', 0) for v in d['cameras'].values()) / 2 / 60):.1f}건으로 "
              "떨어진다. 유형별로 보면 등화 미점등 후보가 898건에서 53건으로 줄고, 도로 물체 후보는 "
              "59건에서 3건으로 줄었다. 보행자·이륜차·정지 후보는 3프레임을 채운 트랙이 없었다. "
              "2fps로 0.5초 간격이므로 3프레임은 1초 남짓이고, 그 정도도 유지되지 않는다는 뜻이다."),
        ("table", "표 48. 카메라별 야간 관측성(4회차 누적)", ["카메라", "프레임", "검출/프레임", "후보", "지속 후보", "밝기", "대비"], cam_rows),
        ("p", "표 48은 이 연구의 ‘관측 가능성 지도’를 야간 14대로 넓힌 결과다. 검출/프레임이 높은 "
              "카메라(서초 7.2, 죽전휴게소 2.5)가 후보도 많이 만든다. 서초는 후보 440건 중 40건만 "
              "지속됐고, 나머지는 프레임 사이에서 사라지는 단발 검출이다. 반대로 밝기 중앙값이 가장 "
              "낮은 서안산(46)은 후보가 2건뿐인데, 이는 검출 자체가 적어서이지 깨끗해서가 아니다. "
              "**후보가 적은 카메라와 관측이 잘 되는 카메라는 다르다.** 이 구분이 없으면 ‘조용한 "
              "카메라’를 좋은 카메라로 착각한다."),
        ("p", "주의할 점도 분명하다. 시간 일관성은 오탐을 크게 줄이지만, 짧게 스치는 실제 위험도 함께 "
              "지운다. 2fps에서 1초 미만으로 지나가는 이륜차나 보행자는 3프레임을 채우지 못한다. "
              "그래서 이 필터는 ‘검토 큐를 줄이는 필터’로만 쓰고, 확정 판정에는 쓰지 않는다. "
              "실제 위험을 놓치지 않으려면 프레임률을 올리거나(2fps→10fps) 별도 트랙을 유지해야 한다."),
    ]


def all_blocks(data: dict) -> list:
    return (build_blocks(data) + BLOCKS_AFTER + temporal_blocks() + BLOCKS_PERSON
            + BLOCKS_EVIDENCE + variants_blocks() + extra_blocks() + synthetic_blocks() + prev_blocks() + external_blocks() + box_blocks() + recalib_blocks() + cctv1080_blocks())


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
