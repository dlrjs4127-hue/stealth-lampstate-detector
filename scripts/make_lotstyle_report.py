import copy

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.table import Table

TEMPLATE = r"C:\Users\miso7\Downloads\2026-10-06_다운로드정리\_문서\독립심화학습 과제보고서_양식반영.docx"
OUT = r"C:\Users\miso7\.aside\u\0\sessions\2026-12-06_CHTxpzwnTsFx6jip\artifacts\독립심화학습 과제보고서_스텔스차량_2026-12-09.docx"
FIGS = r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\report\figs"

doc = Document(TEMPLATE)
body = doc.element.body
kids = list(body)


def textof(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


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


p_h1 = find_p(lambda t: t.startswith("1. 과제 개요"))
p_h2 = find_p(lambda t: t.startswith("1.1 선정 배경"))
p_plain = find_p(lambda t: t.startswith("기존 연구에서 두 가지"))
p_cap = find_p(lambda t: t.startswith("그림 1."))
p_ref = find_p(lambda t: t.startswith("[1] "))

tbl_data = None
for k in kids:
    if k.tag.endswith("}tbl") and "MAE" in textof(k):
        tbl_data = copy.deepcopy(k)
        break
assert tbl_data is not None


def set_text(p_el, text, bold=None):
    runs = p_el.findall(qn("w:r"))
    rpr = None
    if runs:
        rpr = runs[0].find(qn("w:rPr"))
        if rpr is not None:
            rpr = copy.deepcopy(rpr)
    for r in runs:
        p_el.remove(r)
    for tag in ("w:hyperlink", "w:bookmarkStart", "w:bookmarkEnd"):
        for el in p_el.findall(qn(tag)):
            p_el.remove(el)
    if rpr is None:
        rpr = p_el.makeelement(qn("w:rPr"), {})
    if bold is not None:
        for tag in ("w:rStyle", "w:b", "w:bCs"):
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

    def p(self, proto, text):
        el = copy.deepcopy(proto)
        set_text(el, text)
        self.add(el)

    def table(self, rows):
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
                old = trPr.find(qn(tag))
                if old is not None:
                    trPr.remove(old)
            trPr.append(trPr.makeelement(qn("w:cantSplit"), {}))
            if ri == 0:
                trPr.append(trPr.makeelement(qn("w:tblHeader"), {}))
        t = Table(el, doc._body)
        ncol = len(t.rows[0].cells)
        for ri, row in enumerate(rows):
            for ci in range(ncol):
                cell = t.rows[ri].cells[ci]
                ps = cell._tc.findall(qn("w:p"))
                for extra in ps[1:]:
                    cell._tc.remove(extra)
                val = row[ci] if ci < len(row) else ""
                set_text(ps[0], val, None if ri == 0 else False)
        self.add(el)

    def figure(self, path, caption, width_cm=15.0):
        doc.add_picture(path, width=Cm(width_cm))
        pic = doc.paragraphs[-1]
        pic.alignment = 1
        pic.paragraph_format.space_before = Pt(6)
        pic.paragraph_format.space_after = Pt(2)
        pic.paragraph_format.keep_with_next = True
        self.p(p_cap, caption)


for k in list(body):
    if not k.tag.endswith("}sectPr"):
        body.remove(k)

B = Builder()
B.p(p_small, "[양식] 과제보고서")
B.p(p_title, "독립심화학습 과제보고서")

meta = Table(copy.deepcopy(tbl_meta), doc._body)
rows_el = meta._tbl.findall(qn("w:tr"))
if len(rows_el) > 1:
    meta._tbl.remove(rows_el[-1])
cell1 = meta.rows[0].cells[1]
ps = cell1._tc.findall(qn("w:p"))
for extra in ps[2:]:
    cell1._tc.remove(extra)
ps = cell1._tc.findall(qn("w:p"))
set_text(ps[0], "국문) 야간 고정식 ITS CCTV 영상에서 등화를 켜지 않은 차량의 판정 가능성")
set_text(ps[1], "영문) How Far Nighttime Fixed ITS CCTV Can Tell Whether a Vehicle Lamp Is On")
B.add(meta._tbl)

B.p(p_meta1, "교과/구분: 산업경영공학 · 독립심화학습 (야간 영상 인식)    |    구분: 최종 과제보고서")
B.p(p_meta2, "제출자: 이건 (2020103950)    |    지도교수: 김영훈    |    제출일: 2026. 12. 09.")

sumtbl = copy.deepcopy(tbl_sum)
cell = sumtbl.findall(qn("w:tr"))[0].findall(qn("w:tc"))[0]
cps = cell.findall(qn("w:p"))
head = copy.deepcopy(cps[0])
proto_body = copy.deepcopy(cps[1]) if len(cps) > 1 else copy.deepcopy(p_plain)
for cp in cps:
    cell.remove(cp)
set_text(head, "■ 연구 요약")
cell.append(head)
for line in [
    "야간에 등화를 켜지 않은 차량을 고정식 CCTV 영상만으로 가려낼 수 있는지 확인하였습니다. ITS 야간 영상을 3주 동안 "
    "83회차(1,936장) 수집하여 차량 2,111대를 검출하였으나, 후미등이 화면에서 차지하는 크기가 중앙값 11픽셀에 불과하여 "
    "점등 여부를 그대로 판정하기는 어려웠습니다.",
    "원인으로 생각할 수 있는 다섯 가지를 차례로 실험하여 제외하였습니다. 검출 상자를 키우거나 정렬을 맞추어도, 모델을 "
    "바꾸거나 해상도를 올려도, 프레임을 여러 장 모아도 성적은 달라지지 않았습니다. 마지막에 남은 것은 판정 문턱이었고, "
    "문턱을 다시 맞춘 결과 점등 근거 재현율이 0.532에서 0.749로, 이전 캡처에서는 0.706에서 0.807로 올랐습니다.",
    "한편 실제로 등화를 끈 차량은 2,111대 가운데 한 대도 나오지 않았습니다. 유행률의 95% 상한은 0.14%입니다. 이 정도 "
    "빈도라면 이 인프라의 쓰임은 상시 단속보다 판정이 되는 차량에서 예외 후보를 골라 사람이 확인하는 쪽에 가깝습니다.",
]:
    el = copy.deepcopy(proto_body)
    set_text(el, line)
    cell.append(el)
B.add(sumtbl)

B.p(p_h1, "1. 과제 개요 (선정 배경 및 취지, 내용 등)")
B.p(p_h2, "1.1 선정 배경")
B.p(p_plain, "이 과제는 명절 연휴에 등화를 켜지 않은 차량이 얽힌 사고 기사를 보고 시작하였습니다. 야간에 등화를 "
             "켜지 않은 차량은 뒤차가 거리를 가늠하기 어려워 사고 위험이 큽니다. 도로교통법 제37조가 야간 등화를 의무로 두고 "
             "있으나, 실제 단속은 경찰관이 눈으로 확인하는 경우가 대부분입니다. 무인 단속 장비의 성능 기준도 과속이나 신호 "
             "위반, 번호판 판독에 맞추어져 있어 등화 상태를 자동으로 판정하는 항목은 따로 없습니다.")
B.p(p_plain, "이에 본 과제에서는 영상 인식으로 이 부분을 보완할 수 있는지 확인하고자 하였습니다. 다만 모델을 정교하게 "
             "만드는 일보다 현장에서 쓰이는 화질로 판정이 가능한지부터 확인하는 편이 순서라고 판단하였습니다.")
B.p(p_plain, "측정에 사용한 자료는 두 갈래입니다. 같은 차량과 같은 위치에서 등화만 다른 실차 ON/OFF 사진 103쌍을 직접 "
             "라벨링하였고, ITS Open API로 전국 고정식 CCTV 야간 영상을 3주 동안 83회차, 1,936장 수집하였습니다. "
             "카메라는 13대이며 검출된 차량은 2,111대입니다.")

B.p(p_h2, "1.2 무엇을 확인하려 했나")
B.p(p_plain, "처음 목표는 스텔스 차량을 검출하는 모델을 만드는 것이었습니다. 그래서 등화가 켜진 사진과 꺼진 사진을 "
             "모아 라벨을 붙이고 모델을 다시 학습시키는 방식을 먼저 시도하였습니다. 그러나 꺼진 차량 사진 자체를 구하기가 "
             "어려웠고, 학습에 쓸 만큼 모으지 못하였습니다. 실측을 시작한 뒤에도 차량은 잘 검출되는데 점등 여부는 거의 "
             "맞히지 못하였습니다. 결국 라벨을 늘리는 방향을 접고, 차량을 검출한 뒤 붉은 등이 켜져 있는지를 규칙으로 "
             "확인하는 구조로 바꾸었습니다.")
B.p(p_plain, "정리한 연구 질문은 세 가지입니다. 첫째, 720×480 야간 CCTV에서 점등 여부를 판정할 수 있는지, 가능하다면 "
             "차량의 몇 퍼센트까지인지입니다. 둘째, 판정이 되지 않는 이유가 무엇인지입니다. 셋째, 그중 개선할 수 있는 "
             "것은 무엇이며 개선하면 얼마나 나아지는지입니다.")

B.p(p_h1, "2. 과제 수행(연구) 방법")
B.p(p_h2, "2.1 분석 환경")
B.p(p_plain, "영상 처리는 Python과 OpenCV, PyTorch로 수행하였습니다. 차량 검출에는 YOLOv8n을 사용하였고(COCO car/bus/"
             "truck/person), CPU에서 한 프레임당 0.3초가량 소요됩니다. 실측 자료는 ITS Open API의 mp4 스트림 3주치입니다. "
             "여기에 같은 차체에서 램프 픽셀만 지운 합성 미점등 60쌍, 실제 미점등이 등장하는 민간 야간 영상 3편 12대, "
             "1080p 고정 CCTV 30장(차량 176대), ExDark 야간 보행자 120장을 보조 자료로 사용하였습니다.")

B.table([
    ["모델", "하는 일", "학습 자료"],
    ["YOLOv8n (COCO)", "차량 검출. 추가 학습 없이 그대로 사용", "COCO 사전학습"],
    ["CNN", "차량 크롭의 점등 확률", "자체 실차 대응쌍 103쌍"],
    ["대비 모델", "절대 밝기를 빼고 주변 차체와의 대비 8개 특징으로 판정", "같은 103쌍"],
    ["스택", "CNN 확률과 대비 확률을 다시 결합", "학습 분할(train)"],
    ["램프 전용 검출기", "차량이 아닌 램프 자체를 검출(근접 조건)", "램프 라벨 데이터"],
    ["규칙 G (최종)", "밴드 안 후보 픽셀 세기. 학습 없음", "문턱만 데이터로 재보정"],
])

B.p(p_h2, "2.2 판정 방식")
B.p(p_plain, "등화는 차체 아래쪽에 위치하므로 차량 상자의 하단 45%만 잘라 확인하였습니다. 그 안에서 흰색이나 빨간색으로 "
             "밝게 나타나는 픽셀을 세어 3개 이상이면 켜진 것으로 판정하였습니다. 화질이 나빠 판단이 어려운 경우에는 ON과 "
             "OFF 중 하나를 억지로 고르지 않고 UNKNOWN으로 남겼습니다. 화질이 낮은 카메라에서 나온 추정을 통계에 섞으면 "
             "수치가 실제보다 좋아 보이기 때문입니다.")
B.table([
    ["구분", "기준", "설명"],
    ["보는 영역", "차량 상자 하단 45%", "등화가 붙는 위치만 남기고 자릅니다"],
    ["흰색 후보", "V≥190 & S≥40 또는 V≥235", "전조등과 번호판 조명"],
    ["빨간 후보", "R≥130 & R−max(G,B)≥20", "후미등과 제동등(처음 기준은 R≥175·Rd≥40)"],
    ["개수 기준", "3픽셀 이상이면 ON", "1~2픽셀은 잡음과 구분되지 않아 OFF로 셉니다"],
    ["국소 대비", "7×7 대비 22 이상", "주변 차체보다 밝은 픽셀만 후보로 인정합니다"],
    ["고정 광원", "배경값 150 미만이면 제외", "가로등, 차선 도색, 자막을 지웁니다"],
    ["출력", "ON / OFF / UNKNOWN", "판정이 어려우면 비운 채로 남깁니다"],
])

B.p(p_h2, "2.3 실험 설계")
B.p(p_plain, "가장 먼저 부딪힌 문제는 데이터였습니다. 실제 미점등 차량은 관측에서 나오지 않았고, ITS 야간 영상에서 검출한 "
             "차량 2,111대를 모두 확인하여도 해당 사례가 없어 정답 라벨을 만들 수 없었습니다. 공개 데이터셋도 찾아보았으나 "
             "등화 상태 라벨을 가진 야간 CCTV 자료는 없었습니다. 그래서 정답을 대신할 자료를 직접 만들었습니다. 같은 장면에서 "
             "등화만 다른 실차 쌍(103쌍)을 기본 평가에 사용하였고, 차체와 배경을 고정한 채 램프만 바꾼 통제쌍(20쌍, 60쌍)으로 "
             "등화를 보고 있는지 확인하였습니다. 여기에 램프 픽셀을 지운 합성 60쌍, 민간 미점등 영상 12대, 밝기를 0.45배로 "
             "낮춘 조건을 더하여 서로 다른 방식으로 만든 정답이 같은 방향을 가리키는지 비교하였습니다.")
B.table([
    ["구분", "내용", "규모"],
    ["실차 대응쌍", "같은 장면에서 등화만 다른 사진, 학습과 평가의 기본", "103쌍(평가 94쌍)"],
    ["램프 통제쌍", "차체와 배경 조도를 고정하고 램프만 교체", "20쌍 / 60쌍"],
    ["합성 미점등", "같은 차체에서 램프 픽셀만 제거", "60쌍"],
    ["실제 미점등", "민간 야간 영상에 육안으로 라벨", "3편 12대"],
    ["ITS 실측", "고정식 720×480 야간 영상", "83회차 1,936장, 차량 2,111대"],
    ["1080p 고정", "경부선 서초 등 고해상 CCTV", "30장, 차량 176대"],
])

B.figure(FIGS + r"\fig20_removal_control.jpg", "그림 2. 실차 크롭에서 램프 픽셀만 지운 합성 예시(24쌍)", 10.5)
B.p(p_plain, "합성 차량을 만들어 실제 야간 프레임에 얹고 학습시키는 방법도 시도하였습니다. 다만 이렇게 만든 데이터로 학습한 "
             "검출기는 저조도 공개 데이터셋에서 mAP50 0.765를 기록하였으나, 실제 ITS 영상에서는 사람조차 검출되지 않았습니다. "
             "화면 조건이 달라지면 합성으로 만든 특징이 그대로 옮겨지지 않았고, 조도나 밝기를 조정해 원본에 가깝게 맞추어도 "
             "같은 문제가 반복되었습니다.")

B.p(p_h2, "2.4 분석 과정")
B.figure(FIGS + r"\fig1_pipeline.png", "그림 3. 분석 과정", 10.2)
B.p(p_plain, "차량을 검출한 뒤 하단 밴드를 잘라 후보 픽셀을 세고, 3분류로 판정한 다음 육안으로 확인하는 순서입니다. 성적은 "
             "점등 재현율과 미점등 재현율, 차량이 없는 영역에서 ON이 뜨는 오발률로 측정하였습니다.")

B.p(p_h1, "3. 과제 수행(연구) 결과")
B.p(p_h2, "3.1 모델별 성적")
B.p(p_plain, "실차 대응쌍만 보면 학습 모델이 규칙보다 훨씬 좋습니다. CNN은 0.920, 두 모델을 합친 스택은 0.931이었고 규칙은 "
             "0.479였습니다. 그러나 램프만 바꾼 통제쌍에서는 셋 다 0.60 근처로 떨어졌고, 켜진 차를 켜졌다고 맞힌 비율은 "
             "CNN과 스택이 0.20까지 내려갔습니다.")
B.table([
    ["모델", "대응쌍 / 통제쌍", "통제쌍에서 점등을 맞힌 비율"],
    ["규칙(처음 문턱)", "0.479 / 0.725", "0.55"],
    ["CNN", "0.920 / 0.600", "0.20"],
    ["대비 모델", "0.771 / 0.750", "0.60"],
    ["스택(CNN+대비)", "0.931 / 0.600", "0.20"],
])
B.figure(FIGS + r"\fig3_results.png", "그림 4. 모델별 성적", 10.5)
B.p(p_plain, "정확도의 상당 부분이 등화가 아니라 장면 밝기나 차체 명암에서 나온 것으로 보입니다. 실제 야간 영상에서도 점등 "
             "근거율이 CNN 0.741, 규칙 0.718로 차이가 거의 없었습니다. 이 결과를 근거로 등화 자체를 보는 규칙 판정을 최종 "
             "방식으로 삼았습니다.")

B.p(p_h2, "3.2 램프만 바꿨을 때")
B.p(p_plain, "램프만 바꾼 20쌍에서 CNN이 켜진 차를 켜졌다고 맞힌 비율은 0.20이었습니다. 반면 밝기를 특징에서 빼고 주변 "
             "차체와의 대비만 사용한 모델은 0.60이었습니다. 대응쌍에서 가장 높던 스택(0.931)도 통제쌍에서는 CNN 쪽으로 "
             "끌려가 0.600에 머물렀습니다. 두 모델을 함께 두고 의견이 갈리면 UNKNOWN으로 남기는 방식이 이 데이터에서는 "
             "가장 나았습니다.")
B.figure(FIGS + r"\fig4_control.png", "그림 5. 램프 통제쌍 결과", 8.5)

B.p(p_h2, "3.3 실제 야간 영상에 적용한 결과")
B.p(p_plain, "1,936장에서 차량 2,111대를 검출하였습니다. 차량이 없는 빈 영역 5,709곳에서 ON이 뜬 경우는 없었습니다. 배경에서 "
             "등화를 지어내지는 않는다는 뜻입니다. OFF로 판정된 후보는 전체의 0.48%, 28건이었고 전부 육안으로 확인하였는데 "
             "실제로 등화를 끈 차량은 한 대도 없었습니다.")
B.p(p_plain, "검출된 차량 2,111대와 추적한 217대를 모두 눈으로 확인하여도 미점등은 0건이었습니다. 이 정도 표본에서 한 건도 "
             "나오지 않으면 유행률의 95% 상한은 0.14%입니다. 미점등 차량이 실제로 드물다는 점을 감안하면, 이 인프라로 할 수 "
             "있는 일은 상시 단속보다 예외 후보 확인에 가깝습니다.")
B.figure(FIGS + r"\fig6_its_example.jpg", "그림 6. 실제 ITS 야간 영상 적용 예시(상자별 ON/OFF 판정과 신뢰도)", 13.0)

B.p(p_h2, "3.4 판정할 수 있는 차량은 얼마나 되나")
B.p(p_plain, "차량 폭 60px 이상을 판정 가능 기준으로 잡으면 커버리지는 4~9%였습니다. 카메라 13대의 점등 근거율도 0.27에서 "
             "0.94까지 벌어졌고, 판교분기점 19시가 55%로 유일하게 40%를 넘었습니다. 같은 시스템인데 카메라에 따라 성적이 "
             "세 배 넘게 차이 난다는 뜻이며, 이 비율은 모델을 바꾸어도 달라지지 않았습니다. 화각과 거리가 결정합니다.")
B.figure(FIGS + r"\fig12_heatmap.png", "그림 7. 시간대와 카메라별 판정 가능 비율(%)", 7.3)

B.p(p_h2, "3.5 판정이 되지 않는 이유")
B.p(p_plain, "미검출을 데이터 부족으로 정리하면 연구가 거기서 멈춥니다. 그래서 원인이 될 수 있는 것을 모두 세우고 하나씩 "
             "실험으로 제외하였습니다. 검출 상자를 1.5배로 키우거나 최적의 위치로 옮겨도, 모델을 바꾸거나 1080p로 올려도, "
             "프레임을 여러 장 모아도 성적은 그대로였습니다.")
B.table([
    ["가설", "실험과 결과", "판정"],
    ["상자가 작다", "상자를 1.0→1.5배로 확장(차량 1,015대): 0.573→0.570", "기각"],
    ["상자가 어긋났다", "최적 평행이동 9개를 주어도 0.573→0.606에 그침", "기각"],
    ["모델이 약하다", "ExDark로 학습한 검출기 mAP50 0.765, 실제 ITS 사람 검출 0건", "기각"],
    ["해상도가 낮다", "1080p 176대에서 폭 35→67px인데 근거는 11→13px", "기각"],
    ["프레임이 부족하다", "2fps 3프레임 0.027→0.014, 1080p 5fps 0.043→0.043", "부분 인정"],
    ["문턱이 높다", "81조합 격자 탐색 후 0.532→0.749, 0.706→0.807", "채택"],
])
B.p(p_plain, "남은 것은 후미등 증거의 크기(11~13픽셀)와 그 픽셀을 판정하는 문턱이었습니다. 야간이라 어두운 것이 문제라는 "
             "설명과도 맞지 않습니다. 어두워서 신호가 아예 없다면 문턱을 낮추어도 성적이 오르지 않아야 하는데 실제로는 "
             "올랐고, 밝기를 0.45배로 낮춘 조건에서도 검출 차이는 0.02 안쪽이었습니다. 화면에 몇 픽셀만 찍히는 램프를 "
             "판정하느라 생긴 문제에 가깝습니다.")
B.p(p_plain, "후보 픽셀의 색을 차체 색과 비교해 램프 색에 가까운 픽셀만 남기는 조건도 시도하였습니다. 색상 차이와 "
             "채도 기준을 엄격하게 두면 재현율이 0.521로, 느슨하게 두면 0.607로 떨어져 기준 0.749보다 나빴습니다. 야간 "
             "램프는 대부분 포화되어 흰색에 가깝게 찍히고, 11픽셀 수준에서는 차체 색과 섞이기 때문입니다. 빈 영역 오발은 "
             "2.73%에서 1.83~2.10%로 조금 줄었지만 재현율 손실이 커서 채택하지 않았습니다.")

B.p(p_h2, "3.6 문턱을 다시 맞춘 결과")
B.p(p_plain, "문턱을 격자로 탐색하여 다시 맞춘 뒤 세 표본에 적용하였습니다. 이 밤에 촬영한 527장에서 0.532가 0.749로, 이전에 "
             "수집한 968장(차량 1,035대)에서 0.706이 0.807로 올랐고, 통제쌍의 점등 재현율은 0.733에서 0.917이 되었습니다. "
             "미점등을 미점등으로 판정한 비율은 1.000 그대로였습니다.")
B.table([
    ["표본", "처음 문턱", "다시 맞춘 뒤"],
    ["이 밤 회차(527장)", "0.532", "0.749"],
    ["이전 캡처(968장, 차량 1,035대)", "0.706", "0.807"],
    ["통제쌍 점등 재현(60쌍)", "0.733", "0.917"],
])
B.p(p_plain, "대가는 있었습니다. 차량이 없는 빈 영역에서 ON이 뜨는 비율이 0.019에서 0.027로 늘었고, 3프레임 확정을 적용하면 "
             "0.014로 다시 내려갑니다. 재현율과 오발은 서로 맞바꾸는 관계이므로 어느 쪽을 택할지는 쓰임새에 따라 달라집니다.")

B.p(p_h2, "3.7 정답이 없을 때 확인한 방법")
B.p(p_plain, "합성으로 램프만 지운 60쌍에서는 미점등 재현율이 1.000, 점등 재현율이 0.733(다시 맞춘 뒤 0.917)이었습니다. 실제 "
             "미점등이 담긴 민간 영상 3편 12대에서는 규칙 판정이 육안 라벨과 12대 모두 일치하였습니다. 차체와 배경, 조도를 "
             "고정한 통제쌍은 성적이 떨어진 이유가 등화 때문인지 장면 차이 때문인지 구분해 주고, 민간 영상은 실제로 등화를 "
             "끈 차량이 어떻게 찍히는지 보여 줍니다.")
B.figure(FIGS + r"\fig24_yt_real.jpg", "그림 8. 실제 미점등 영상 12대", 9.5)

B.p(p_h2, "3.8 이 결과로 할 수 있는 일")
B.p(p_plain, "판정이 되는 차량에 대해서만 ON과 OFF를 말하고 나머지는 UNKNOWN으로 남겨 커버리지를 함께 보고하는 방식이 "
             "현실적입니다. 카메라를 새로 설치할 때 차량 폭 60px 확보를 기준에 넣으면 판정 가능 차량이 5~10배 늘어납니다. "
             "반대로 현재 화질 그대로 상시 단속을 하겠다는 계획은 수치가 뒷받침하지 않습니다.")

B.p(p_h1, "4. 결론 및 제언")
B.p(p_h2, "4.1 결론")
B.p(p_plain, "720×480 야간 CCTV에서 등화 판정은 조건부로만 가능합니다. 차량의 4~9%에서만 판정이 되었고, 판정이 되지 않는 "
             "이유는 모델이 아니라 후미등이 화면에서 차지하는 크기와 판정 문턱이었습니다. 문턱을 데이터로 다시 맞추면 "
             "재현율이 8~22%p 오르고 미점등 판정은 그대로 유지됩니다. 실제 미점등 차량은 2,111대에서 0건이었으며, 이는 "
             "이 인프라의 쓰임이 단속보다 예외 확인에 있다는 쪽을 가리킵니다.")
B.p(p_h2, "4.2 한계")
B.p(p_plain, "실제 미점등 표본이 없어 현장 재현율은 합성과 민간 영상으로 갈음하였습니다. 720×480 고정식 한 종류를 3주 동안 "
             "관측한 결과이므로 계절이나 기상이 달라졌을 때를 말하기는 어렵습니다. 초당 25프레임 원본을 구하지 못해 시간축 "
             "판정의 이득도 2fps와 5fps 조건에서만 측정하였습니다.")
B.p(p_h2, "4.3 제언")
B.p(p_plain, "거리를 줄인 조건, 예를 들어 차량에 부착한 카메라나 터널 입구처럼 가까이 촬영하는 위치에서 재현율을 다시 "
             "측정하는 것이 다음 순서입니다. 판정 가능 차량이 많은 카메라부터 시범 적용하여 운영 부담이 얼마나 되는지 "
             "확인하는 일도 필요합니다. 등화 상태 라벨이 붙은 공개 야간 CCTV 데이터가 있어야 성능을 제대로 비교할 수 있으므로, "
             "최종 보고서 제출 전까지는 ITS Open API를 통해 야간 영상 수집을 계속하면서 재보정한 기준이 다른 카메라와 시간대에서도 "
             "유지되는지 확인하겠습니다. 이후에는 거리를 줄인 조건과 시간축 판정을 결합하는 방향으로 발전시키고자 합니다.")

B.p(p_h1, "5. 참고문헌 및 조사기관")
for r in [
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
]:
    B.p(p_ref, r)

B.p(p_h1, "부록. 사용 환경과 산출물")
B.p(p_plain, "실험에 쓴 모델과 파일을 남겨 재현할 수 있게 하였습니다. 저장소는 github.com/dlrjs4127-hue/"
             "stealth-lampstate-detector이며, 원본 야간 영상은 용량과 권리 문제로 저장소에 넣지 않았습니다.")
B.table([
    ["항목", "내용", "비고"],
    ["실행 환경", "Python 3.12, OpenCV 5.1, PyTorch 2.15", "Ultralytics 8.4, CPU 0.3초/프레임"],
    ["차량 검출", "yolov8n.pt (COCO car/bus/truck/person)", "960 입력 ONNX 모델도 사용"],
    ["점등 CNN", "models/lamp_cnn_best.pt", "자체 실차 대응쌍 103쌍 학습"],
    ["램프 검출기", "models/lamp_det.pt, models/lamp_det.onnx", "램프 라벨 데이터 학습"],
    ["대비·스택", "models/lamp_contrast_model.json", "models/lamp_stack_v4.json"],
    ["결과 파일", "results/prev_validate.json, rule_G.json", "k_sweep.json, hue_gate.json"],
    ["분석 코드", "src/rule_G.py, src/k_sweep.py, src/hue_gate.py", "src/cctv1080_blocks.py 등"],
    ["개인정보", "번호판 높이 3~5픽셀, 판독 불가", "원본 영상은 보관하지 않음"],
])
B.p(p_plain, "2026.   12.   09.")
B.p(p_plain, "제출자 : 이건                                    (인)")

doc.save(OUT)
print("saved", OUT)



