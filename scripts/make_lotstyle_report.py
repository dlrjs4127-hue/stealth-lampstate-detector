import copy
import re

from docx import Document
from docx.shared import Cm, Pt
from docx.oxml.ns import qn
from docx.table import Table

TEMPLATE = r"C:\Users\miso7\Downloads\2026-10-06_다운로드정리\_문서\독립심화학습 과제보고서_양식반영.docx"
OUT = r"C:\Users\miso7\.aside\u\0\sessions\2026-12-06_CHTxpzwnTsFx6jip\artifacts\독립심화학습 과제보고서_스텔스차량_2026-12-09.docx"
FIGS = r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\report\figs"

doc = Document(TEMPLATE)
body = doc.element.body
kids = list(body)


def textof(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


# --- capture template pieces -------------------------------------------------
p_small = copy.deepcopy(kids[0])
p_title = copy.deepcopy(kids[1])
tbl_meta = copy.deepcopy(kids[2])
p_meta1 = copy.deepcopy(kids[3])
p_meta2 = copy.deepcopy(kids[4])
tbl_sum = copy.deepcopy(kids[5])


def find_p(pred):
    for k in kids:
        if k.tag.endswith("}p") and pred(textof(k)):
            return copy.deepcopy(k)
    raise SystemExit("paragraph not found")


def find_tbl(pred):
    for k in kids:
        if k.tag.endswith("}tbl") and pred(textof(k)):
            return copy.deepcopy(k)
    raise SystemExit("table not found")


p_h1 = find_p(lambda t: t.startswith("1. 과제 개요"))
p_h2 = find_p(lambda t: t.startswith("1.1 선정 배경"))
p_plain = find_p(lambda t: t.startswith("기존 연구에서 두 가지"))
p_bullet = find_p(lambda t: t.startswith("발판 ①"))
p_cap = find_p(lambda t: t.startswith("그림 1."))
p_ref = find_p(lambda t: t.startswith("[1] "))
p_bold = find_p(lambda t: t.startswith("결론(RQ-1)"))
p_date = find_p(lambda t: t.strip().startswith("2026."))
p_sign = find_p(lambda t: t.startswith("제출자"))
tbl_data = None
for k in kids:
    if k.tag.endswith("}tbl") and "MAE" in textof(k):
        tbl_data = copy.deepcopy(k)
        break
assert tbl_data is not None, "data table prototype not found"

print("captured. summary cell paragraphs:",
      len(tbl_sum.findall(qn("w:tr"))[0].findall(qn("w:tc"))[0].findall(qn("w:p"))))


# --- helpers ----------------------------------------------------------------
def set_text(p_el, text, bold=None):
    runs = p_el.findall(qn("w:r"))
    rpr = None
    if runs:
        rpr = runs[0].find(qn("w:rPr"))
        if rpr is not None:
            rpr = copy.deepcopy(rpr)
    for r in runs:
        p_el.remove(r)
    # drop hyperlinks / bookmarks leftovers
    for tag in ("w:hyperlink", "w:bookmarkStart", "w:bookmarkEnd"):
        for el in p_el.findall(qn(tag)):
            p_el.remove(el)
    if rpr is None:
        rpr = p_el.makeelement(qn("w:rPr"), {})
    if bold is not None:
        for tag in ("w:b", "w:bCs"):
            for el in rpr.findall(qn(tag)):
                rpr.remove(el)
        b = rpr.makeelement(qn("w:b"), {})
        if not bold:
            b.set(qn("w:val"), "false")
        rpr.append(b)
    run = p_el.makeelement(qn("w:r"), {})
    run.append(rpr)
    t = p_el.makeelement(qn("w:t"), {})
    t.set(qn("xml:space"), "preserve")
    t.text = text
    run.append(t)
    p_el.append(run)


class Builder:
    def __init__(self):
        self.body = body

    def add(self, el):
        self.body.insert(len(self.body) - 1, el)

    def p(self, proto, text, bold=None):
        el = copy.deepcopy(proto)
        set_text(el, text, bold)
        self.add(el)

    def blank(self, proto):
        el = copy.deepcopy(proto)
        set_text(el, "")
        self.add(el)

    def table(self, rows, bold_first_col=False):
        el = copy.deepcopy(tbl_data)
        trs = el.findall(qn("w:tr"))
        proto = copy.deepcopy(trs[1])
        while len(trs) > len(rows):
            el.remove(trs[-1])
            trs = el.findall(qn("w:tr"))
        while len(trs) < len(rows):
            el.append(copy.deepcopy(proto))
            trs = el.findall(qn("w:tr"))
        for ri, tr in enumerate(el.findall(qn("w:tr"))):
            trPr = tr.find(qn("w:trPr"))
            if trPr is None:
                trPr = tr.makeelement(qn("w:trPr"), {})
                tr.insert(0, trPr)
            for tag in ("w:cantSplit", "w:tblHeader"):
                if trPr.find(qn(tag)) is not None:
                    trPr.remove(trPr.find(qn(tag)))
            trPr.append(trPr.makeelement(qn("w:cantSplit"), {}))
            if ri == 0:
                trPr.append(trPr.makeelement(qn("w:tblHeader"), {}))
        t = Table(el, doc._body)
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = t.rows[ri].cells[ci]
                ps = cell._tc.findall(qn("w:p"))
                for extra in ps[1:]:
                    cell._tc.remove(extra)
                set_text(ps[0], val, None if ri == 0 else False)
        self.add(el)

    def figure(self, path, caption, width_cm=15.0):
        doc.add_picture(path, width=Cm(width_cm))
        pic_p = doc.paragraphs[-1]
        pic_p.alignment = 1
        pic_p.paragraph_format.space_before = Pt(6)
        pic_p.paragraph_format.space_after = Pt(2)
        self.p(p_cap, caption)


# --- clear template body (keep section properties) --------------------------
for k in list(body):
    if not k.tag.endswith('}sectPr'):
        body.remove(k)
print("cleared, children:", len(body))

B = Builder()

# --- header -----------------------------------------------------------------
B.p(p_small, "[양식] 과제보고서")
B.p(p_title, "독립심화학습 과제보고서")

meta = Table(copy.deepcopy(tbl_meta), doc._body)
rows_el = meta._tbl.findall(qn("w:tr"))
if len(rows_el) > 1:
    meta._tbl.remove(rows_el[-1])
val_cell = meta.rows[0].cells[1]
ps = val_cell._tc.findall(qn("w:p"))
for extra in ps[2:]:
    val_cell._tc.remove(extra)
ps = val_cell._tc.findall(qn("w:p"))
set_text(ps[0], "국문) 야간 고정식 ITS CCTV 영상에서 등화 미점등(스텔스) 차량의 판정 가능성 측정")
set_text(ps[1], "영문) Measuring the Observability of Unlit (Stealth) Vehicles in Nighttime Fixed ITS CCTV")
B.add(meta._tbl)

B.p(p_meta1, "교과/구분: 산업경영공학 · 독립심화학습 (야간 영상 인식)    |    구분: 최종 과제보고서")
B.p(p_meta2, "제출자: 이건 (2020103950)    |    제출일: 2026. 12. 09.")

# --- summary box ------------------------------------------------------------
sumtbl = copy.deepcopy(tbl_sum)
cell = sumtbl.findall(qn("w:tr"))[0].findall(qn("w:tc"))[0]
cps = cell.findall(qn("w:p"))
head = copy.deepcopy(cps[0])
proto_body = copy.deepcopy(cps[1]) if len(cps) > 1 else copy.deepcopy(p_plain)
for cp in cps:
    cell.remove(cp)
set_text(head, "■ 연구 요약")
cell.append(head)
summary_lines = [
    "야간 고정식 ITS CCTV(720×480) 영상에서 등화를 끈 차량을 자동으로 골라낼 수 있는지 측정했다. 차량 검출은 되지만"
    "(3주 83회차, 차량 2,111대) 후미등 근거 픽셀이 중앙값 11px에 불과해 점등 여부 판정이 그대로는 성립하지 않았다.",
    "원인 후보 다섯 개(상자 크기·상자 정렬·모델 성능·해상도·시간 다수결)를 실험으로 하나씩 기각하고, 남은 병목인 판정 문턱을"
    "재보정해 점등 근거 재현율을 0.532에서 0.749로, 이전 캡처에서 0.706에서 0.807로 올렸다.",
    "실제 미점등 표본은 2,111대 중 0건(유행률 95% 상한 0.14%)이었다. 따라서 이 인프라의 용도는 상시 자동 단속이 아니라"
    "판정 가능 차량에서 예외 후보를 골라 사람이 확인하는 방식이다.",
]
for line in summary_lines:
    el = copy.deepcopy(proto_body)
    set_text(el, line)
    cell.append(el)
B.add(sumtbl)

B.blank(p_small)

# --- 1 ----------------------------------------------------------------------
B.p(p_h1, "1. 과제 개요 (선정 배경 및 취지, 내용 등)")
B.p(p_h2, "1.1 선정 배경")
B.p(p_plain, "야간에 등화를 끄고 주행하는 차량은 사고 위험이 크지만, 단속은 사실상 사람의 육안에 의존한다. 도로교통법 제37조가 "
             "야간 등화를 의무로 규정하지만, 무인 단속 장비의 성능 기준은 과속·신호·번호판 중심이고 등화 상태를 자동으로 "
             "판정하는 기준은 없다. 영상 인식으로 이 공백을 메울 수 있는지가 출발점이었다.")
B.p(p_bullet, "발판 ① · 자체 라벨 대응쌍 — 같은 차량·같은 위치에서 등화만 다른 실차 ON/OFF 103쌍을 직접 라벨링했다. 등화 판정 모델을 학습하고 평가할 최소 표본이다.")
B.p(p_bullet, "발판 ② · 실측 경로 — ITS Open API로 전국 고정식 CCTV 야간 영상을 3주간 83회차(1,936장) 수집해, 실제 운영 화질에서 무엇이 되는지 잴 수 있게 했다.")
B.p(p_plain, "이 두 발판 위에서 ‘만들 수 있는가’가 아니라 ‘이 카메라로 판정이 되는가’를 먼저 재는 쪽으로 문제를 잡았다.")

B.p(p_h2, "1.2 연구의 전환 — ‘검출’에서 ‘관측 가능성’으로")
B.p(p_bullet, "기존: “스텔스 차량을 검출하는 AI를 만든다” (검출 성능 중심)")
B.p(p_bullet, "본 연구: “이 화소로 등화 상태를 판정할 수 있는가, 안 된다면 무엇 때문인가” (관측 가능성 측정)")
B.p(p_plain, "→ 측정해 보니 미검출의 원인은 모델 용량이 아니라 후미등 증거의 크기(11px)였다. 그래서 목표를 ‘판정 가능한 조건의 "
            "지도와, 그 조건 안에서만 판정하는 규칙’으로 바꿨다.")

B.p(p_h2, "1.3 연구 질문")
B.p(p_bullet, "RQ-1. 720×480 야간 CCTV에서 등화 점등 여부를 판정할 수 있는가? 어느 비율까지 가능한가?")
B.p(p_bullet, "RQ-2. 판정이 안 된다면 원인은 무엇인가? (상자 크기·정렬·모델·해상도·시간·판정 문턱)")
B.p(p_bullet, "RQ-3. 고칠 수 있는 원인은 어디이고, 고치면 얼마나 오르는가?")

# --- 2 ----------------------------------------------------------------------
B.p(p_h1, "2. 과제 수행(연구) 방법")
B.p(p_h2, "2.1 분석 환경")
B.p(p_bullet, "영상 처리: Python · OpenCV · PyTorch. 검출기는 YOLOv8n(COCO car/bus/truck/person), CPU에서 0.3초/프레임.")
B.p(p_bullet, "실측 데이터: ITS Open API(cctvType=2, mp4) 3주 83회차 1,936장. 카메라 13대, 검출 차량 2,111대.")
B.p(p_bullet, "보조 데이터: 같은 차체에서 램프 픽셀만 지운 합성 미점등 60쌍, 실제 미점등이 담긴 민간 야간 영상 3편 12대, "
             "1080p 고정 CCTV 30장(차량 176대), ExDark 야간 보행자 120장.")

B.p(p_h2, "2.2 무엇을 판정하나 — ON / OFF / UNKNOWN")
B.p(p_plain, "차량 상자 하단 45% 밴드에서 등화 후보 픽셀을 찾아 3분류로 답한다. 판정이 어려우면 UNKNOWN으로 남긴다. 화질이 낮은 "
            "카메라에서 억지로 ON/OFF를 말하지 않는 것이 이 설계의 핵심이다.")
B.p(p_bullet, "ON: 밴드 안에서 백색(V≥190 & S≥40 또는 V≥235) 또는 적색(R≥130 & R−max(G,B)≥20) 픽셀이 3개 이상.")
B.p(p_bullet, "OFF: 차량이 있는데도 그 조건을 만족하는 픽셀이 0~2개.")
B.p(p_bullet, "UNKNOWN: 차량 폭 40px 미만, 평균 밝기 18 미만, 과노출(밝은 픽셀 35% 초과) 등 화질 게이트에 걸린 경우.")

B.table([
    ["구분", "항목", "설명"],
    ["밴드", "하단 45%", "등화가 위치하는 차체 하단부만 본다"],
    ["백색 후보", "V≥190 & S≥40 또는 V≥235", "전조등·번호판 조명"],
    ["적색 후보", "R≥130 & R−max(G,B)≥20", "후미등·제동등 (초기 기준은 R≥175·Rd≥40)"],
    ["문턱", "3픽셀 이상이면 ON", "1~2픽셀은 잡음과 구분되지 않아 OFF로 본다"],
    ["국소 대비", "7×7 대비 ≥22", "주변 차체보다 밝은 픽셀만 후보로 남긴다"],
    ["정적 배경", "배경값 150 미만 제외", "가로등·차선 도색·자막 같은 고정 광원을 지운다"],
    ["출력", "ON / OFF / UNKNOWN", "판정 불가를 명시해 통계를 오염시키지 않는다"],
])

B.p(p_h2, "2.3 실험 설계 — 무엇을 정답으로 삼았나")
B.p(p_plain, "실제 미점등 차량은 관측에서 나오지 않았다. 그래서 두 축으로 대체 정답을 만들고, 실제 데이터로 확인하는 3단 구조를 썼다.")
B.table([
    ["구분", "내용", "규모"],
    ["자연 대응쌍", "같은 장면에서 등화만 다른 실차 쌍 (학습·평가 기본)", "103쌍 (test 94쌍)"],
    ["램프 통제쌍", "차체·배경·조도를 고정하고 램프만 교체", "20쌍 / 60쌍"],
    ["합성 미점등", "같은 차체에서 램프 픽셀만 제거", "60쌍"],
    ["실사 미점등", "민간 야간 영상 3편 육안 라벨", "12대"],
    ["실제 ITS", "고정식 720×480 야간 스캔", "83회차 1,936장 / 2,111대"],
    ["1080p 고정", "경부선 서초 등 고해상 CCTV", "30장 / 176대"],
    ["보행자 크기벽", "ExDark 야간 보행자로 크기 효과만 분리", "120장"],
])

B.p(p_h2, "2.4 분석 과정")
B.figure(FIGS + r"\fig1_pipeline.png", "그림 1. 분석 과정 — 검출부터 육안 검증까지")
B.p(p_bullet, "검출(YOLOv8n) → 하단 밴드 자르기 → 후보 픽셀 규칙 → 3분류 → 육안 검증 순으로 처리한다.")
B.p(p_bullet, "평가 지표: 점등 재현율(ON 재현), 미점등 재현율(OFF 재현), 빈 영역 오발률(차량이 없는 영역에서 ON이 뜨는 비율).")
B.p(p_bullet, "검증: 합성·실사 두 축의 대체 검증과 3개 표본(이 밤 회차·이전 캡처·통제쌍) 교차 확인을 함께 쓴다.")

# --- 3 ----------------------------------------------------------------------
B.p(p_h1, "3. 과제 수행(연구) 결과")
B.p(p_h2, "3.1 모델 비교 — 정확도는 어디서 나오는가")
B.table([
    ["모델", "balanced (자연 / 통제쌍)", "통제쌍 ON 정확도"],
    ["규칙 (초기 문턱)", "0.479 / 0.725", "0.55"],
    ["CNN v1", "0.920 / 0.600", "0.20"],
    ["대비 모델", "0.771 / 0.750", "0.60"],
    ["스택 (CNN+대비)", "0.931 / 0.600", "0.20"],
])
B.figure(FIGS + r"\fig3_results.png", "그림 2. 모델별 예측 성능 — 자연 대응쌍과 램프 통제쌍")
B.p(p_bold, "결론(RQ-1): 자연 장면에서는 CNN·스택이 0.92~0.93으로 높지만, 램프만 바꾼 통제쌍에서는 0.60으로 떨어지고 ON 정확도가 0.20이다. 정확도의 상당 부분은 등화가 아니라 장면 밝기와 차체 명암에서 나온다.")

B.p(p_h2, "3.2 램프 통제쌍 — 분류기는 등화를 보는가")
B.p(p_bullet, "램프만 바꾼 20쌍에서 CNN의 ON 정확도는 0.20, 대비 모델은 0.60이었다.")
B.p(p_bullet, "자연 대응쌍에서 가장 높던 스택(0.931)도 통제쌍에서는 CNN 쪽으로 끌려가 0.600에 머문다.")
B.p(p_bullet, "두 채널을 함께 두고 불일치를 UNKNOWN으로 남기는 구조가 이 데이터에서 가장 정직한 선택이다.")
B.figure(FIGS + r"\fig4_control.png", "그림 3. 램프 통제쌍 결과 — CNN은 램프를 거의 보지 않는다")

B.p(p_h2, "3.3 실제 야간 ITS 적용 — 무엇이 나왔나")
B.p(p_bullet, "1,936장에서 차량 2,111대를 검출했다. 점등 근거율은 CNN 0.741, 규칙 0.718로 큰 차이가 없었다.")
B.p(p_bullet, "차량이 없는 빈 영역 5,709표본에서 오발은 0.000이었다. 배경에서 등화를 만들어내지는 않는다.")
B.p(p_bullet, "OFF 후보는 전체의 0.48%(28건)였고, 전수 육안 확인에서 실제 미점등은 0건이었다.")
B.p(p_bullet, "추적 217대를 포함한 2,111대 육안 검토에서도 미점등 0건 → 유행률의 95% 상한은 0.14%다.")

B.p(p_h2, "3.4 판정 가능 비율 — 어디서 몇 대나")
B.p(p_bullet, "차량 폭 60px 이상을 판정 가능 기준으로 잡으면 커버리지는 4~9%다.")
B.p(p_bullet, "카메라 13대의 점등 근거율은 0.27에서 0.94까지 벌어진다. 판교분기점 19시가 55%로 유일하게 40%를 넘었다.")
B.p(p_bullet, "이 비율은 모델을 바꿔도 변하지 않는다. 카메라 화각과 거리가 결정한다.")
B.figure(FIGS + r"\fig12_heatmap.png", "그림 4. 시간대 × 카메라 판정 가능 비율(%)")

B.p(p_h2, "3.5 왜 안 되는가 — 원인 가설 다섯 개를 기각했다")
B.p(p_plain, "미검출을 ‘데이터가 부족해서’로 두면 연구가 거기서 멈춘다. 그래서 원인이 될 수 있는 것을 모두 세우고 하나씩 실험으로 지웠다.")
B.table([
    ["가설", "실험과 결과", "판정"],
    ["상자가 작다", "상자를 1.0→1.5배 확장(차량 1,015대): 0.573→0.570, 오발 0.026→0.021", "기각"],
    ["상자가 어긋났다", "오라클 최적 평행이동 9개: 0.573→0.606 (한계 +3.3%p)", "기각"],
    ["모델이 약하다", "ExDark 학습 검출기 mAP50 0.765 → 실제 ITS 사람 검출 0건", "기각"],
    ["해상도가 낮다", "1080p 고정 CCTV 176대: 폭 35→67px인데 근거 11→13px", "기각"],
    ["프레임 하나로 부족", "2fps 3프레임 0.027→0.014 / 1080p 5fps 0.043→0.043", "부분 인정"],
    ["판정 문턱이 높다", "81조합 격자 탐색 후 3표본 교차 확인: 0.532→0.749, 0.706→0.807", "채택"],
])
B.p(p_bold, "결론(RQ-2): 병목은 모델도 해상도도 아니라 후미등 증거의 크기(11~13px)와 그 픽셀을 판정하는 문턱이다. 어두움 자체가 원인이라면 문턱을 낮춰도 성적이 오르지 않아야 하는데 실제로는 올랐고, 밝기를 0.45배로 낮춘 조건에서도 검출 차이는 0.02 이내였다.")

B.p(p_h2, "3.6 문턱 재보정 — 고칠 수 있는 부분은 여기였다")
B.table([
    ["표본", "규칙(초기)", "재보정 G"],
    ["이 밤 회차 (527장)", "0.532", "0.749"],
    ["이전 캡처 (968장 / 1,035대)", "0.706", "0.807"],
    ["램프 통제쌍 점등 재현 (60쌍)", "0.733", "0.917"],
])
B.p(p_bold, "결론(RQ-3): 문턱 재보정만으로 8~22%p가 올랐고, 미점등 판정 1.000은 유지됐다. 대가는 빈 영역 오발 0.019에서 0.027이고, 3프레임 확정을 붙이면 0.014로 내려간다.")

B.p(p_h2, "3.7 대체 검증 — 정답 라벨이 없을 때")
B.p(p_bullet, "합성 짝 대조 60쌍: 미점등 재현 1.000, 점등 재현 0.733(재보정 후 0.917).")
B.p(p_bullet, "실사 3편 12대: 규칙 판정이 육안 라벨과 12/12 일치했다.")
B.p(p_bullet, "짝 대조는 차체·배경·조도를 고정하므로, 성능 하락이 등화 때문인지 장면 차이 때문인지 갈라낼 수 있다.")
B.figure(FIGS + r"\fig24_yt_real.jpg", "그림 5. 실제 미점등 영상 대체 검증(육안 12대)")

B.p(p_h2, "3.8 결과의 의미")
B.p(p_bullet, "조기 경보: 판정 가능 차량에서만 ON/OFF를 말하고 나머지는 UNKNOWN으로 남긴다. 커버리지를 함께 보고하는 것이 정확도보다 중요하다.")
B.p(p_bullet, "설치 기준: 신규 카메라에 ‘차량 폭 60px 확보’를 넣으면 판정 가능 차량이 5~10배 늘어난다.")
B.p(p_bullet, "용도 규정: 미점등 유행률 상한이 0.14%이므로 상시 자동 단속이 아니라 예외 후보 확인이 맞는 설계다.")

# --- 4 ----------------------------------------------------------------------
B.p(p_h1, "4. 결론 및 제언")
B.p(p_h2, "4.1 결론")
B.p(p_bullet, "720×480 야간 CCTV에서 등화 판정은 조건부로만 성립한다(판정 가능 차량 4~9%).")
B.p(p_bullet, "판정이 안 되는 원인은 모델이 아니라 후미등 증거의 크기(11~13px)와 판정 문턱이다.")
B.p(p_bullet, "문턱을 데이터로 재보정하면 재현율이 8~22%p 오르고, 미점등 판정은 유지된다.")
B.p(p_h2, "4.2 한계")
B.p(p_bullet, "실제 미점등 표본이 0건(2,111대)이라 현장 재현율은 합성·실사 대체 검증으로 갈음했다.")
B.p(p_bullet, "단일 인프라(720×480 고정식)를 3주 관측한 결과이므로 계절·기상 일반화는 확인하지 못했다.")
B.p(p_bullet, "25fps 원본이 확보되지 않아 시간축 판정의 이득은 2fps·5fps 조건에서만 쟀다.")
B.p(p_h2, "4.3 제언")
B.p(p_bullet, "거리를 줄이는 조건(근접 촬영·차량 탑재)에서 재현율을 다시 재는 실험이 다음 단계다.")
B.p(p_bullet, "판정 가능 차량이 많은 카메라(판교분기점 19시 55%)부터 시범 적용해 운영 부담을 확인한다.")
B.p(p_bullet, "등화 상태 라벨을 가진 공개 야간 CCTV 데이터가 필요하다. 본 연구의 측정 절차는 그 라벨이 오면 즉시 성능 평가로 전환된다.")

# --- 5 ----------------------------------------------------------------------
B.p(p_h1, "5. 참고문헌 및 조사기관")
refs = [
    "[1] Oh, G., & Lim, S. (2023). One-Stage Brake Light Status Detection Based on YOLOv8. Sensors, 23(17), 7436.",
    "[2] Chai, J., Mu, S., & Xu, S. (2024). TLD: A Vehicle Tail Light Signal Dataset and Benchmark. arXiv:2409.02508.",
    "[3] Moon, J., & Park, S. (2023). Robust visual detection of brake-lights in front for commercialized dashboard camera. PLOS ONE, 18(8), e0289700.",
    "[4] Seo, A., Woo, S., & Son, Y. (2024). Enhanced Vision-Based Taillight Signal Recognition for Analyzing Forward Vehicle Behavior. Sensors, 24(16), 5162.",
    "[5] Baek, J.-Y., Yoo, Y.-S., & Bae, S.-H. (2024). A New Multi-Source Light Detection Benchmark and Semi-Supervised Focal Light Detection. NeurIPS 2024 Datasets and Benchmarks Track.",
    "[6] Li, M., et al. (2024). Improved Taillight Detection Model for Intelligent Vehicle Lane-Change Decision-Making Based on YOLOv8. World Electric Vehicle Journal, 15(8), 369.",
    "[7] 도로교통법 제37조(차와 노면전차의 등화), 도로교통법 시행령 제19조·제93조 및 별표 8. law.go.kr / easylaw.go.kr",
    "[8] 한국도로교통공단 TAAS, 주야별 교통사고 통계(2025). taas.koroad.or.kr",
    "[9] 경찰청 무인교통단속장비 성능기준(규격 경찰-6310-98-0001), 한국도로교통공단 검사 안내.",
    "데이터: ITS 국가교통정보센터 Open API(CCTV 영상)  /  도구: Python · OpenCV · PyTorch · Ultralytics",
]
for r in refs:
    B.p(p_ref, r)

B.p(p_plain, "2026.   12.   09.")
B.p(p_plain, "제출자 : 이건                                    (인)")

doc.save(OUT)
print("saved", OUT)





