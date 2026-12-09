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
set_text(ps[0], "국문) 야간 고정식 CCTV 영상에서 등화 미점등 차량의 판정 가능성")
set_text(ps[1], "영문) How Far Nighttime CCTV Can Tell Whether a Vehicle Lamp Is On")
B.add(meta._tbl)

B.p(p_meta1, "교과/구분: 산업경영공학 · 독립심화학습 (야간 영상 인식)    |    구분: 최종 과제보고서")
B.p(p_meta2, "제출자: 이건 (2020103950)    |    지도교수: 김영훈    |    제출일: 2026. 12. 09.")

B.p(p_h2, "초록")
B.p(p_plain, "야간에 등화를 켜지 않은 차량을 고정식 CCTV 영상만으로 판정할 수 있는지 확인하였습니다.")
B.p(p_plain, "ITS 야간 영상 3주치(83회차, 1,936장)에서 차량 2,111대를 검출하고, 차량 상자 하단 45%의 후보 픽셀을 "
             "세어 ON, OFF, UNKNOWN으로 나누었습니다.")
B.p(p_plain, "후미등이 화면에서 차지하는 크기는 중앙값 11픽셀이었습니다. 판정이 가능한 차량은 전체의 4~9%였습니다.")
B.p(p_plain, "원인 후보 다섯 가지를 실험으로 제외한 결과, 병목은 모델이 아니라 판정 문턱이었습니다. 문턱을 다시 맞추어 "
             "점등 재현율을 0.532에서 0.749로 올렸습니다.")
B.p(p_plain, "실제 미점등 차량은 2,111대에서 0건이었습니다. 이 화질에서는 상시 단속이 어렵고, 예외 후보를 골라 사람이 "
             "확인하는 용도에 맞습니다.")

B.p(p_h1, "1. 서론")
B.p(p_h2, "1.1 배경")
B.p(p_plain, "이 과제는 명절 연휴에 등화를 켜지 않은 차량이 얽힌 사고 기사를 보고 시작하였습니다. 야간 무등화 차량은 "
             "뒤차가 거리를 가늠하기 어려워 위험이 큽니다.")
B.p(p_plain, "현재 단속은 경찰관의 육안에 의존합니다. 무인 단속 장비의 성능 기준도 과속, 신호 위반, 번호판 판독에 "
             "맞추어져 있어 등화 항목은 따로 없습니다.")

B.p(p_h2, "1.2 접근")
B.p(p_plain, "처음에는 등화 상태를 학습하는 모델을 만들려 하였습니다. 그러나 꺼진 차량 사진을 구하기 어려워 학습에 쓸 "
             "표본을 모으지 못하였습니다.")
B.p(p_plain, "그래서 방향을 바꾸었습니다. 차량을 검출한 뒤 후미등이 켜져 있는지를 규칙으로 확인하는 구조입니다. 학습이 "
             "필요 없고 CPU에서 동작합니다.")

B.p(p_h2, "1.3 연구 질문")
B.p(p_plain, "첫째, 720×480 야간 CCTV에서 점등 여부를 판정할 수 있는가.")
B.p(p_plain, "둘째, 판정이 되지 않는 이유는 무엇인가.")
B.p(p_plain, "셋째, 개선할 수 있는 부분은 어디이고 얼마나 나아지는가.")

B.p(p_h1, "2. 방법")
B.p(p_h2, "2.1 데이터")
B.p(p_plain, "실제 미점등 표본이 없어 정답을 대신할 자료를 직접 만들었습니다. 실차 대응쌍 103쌍을 기본 평가에 쓰고, "
             "램프만 바꾼 통제쌍과 램프를 지운 합성으로 보완하였습니다.")
B.table([
    ["구분", "내용", "규모"],
    ["실차 대응쌍", "같은 장면에서 등화만 다른 사진", "103쌍(평가 94쌍)"],
    ["램프 통제쌍", "차체와 배경 고정, 램프만 교체", "20쌍 / 60쌍"],
    ["합성 미점등", "같은 차체에서 램프 픽셀만 제거", "60쌍"],
    ["민간 미점등", "야간 영상에 육안 라벨", "3편 12대"],
    ["ITS 실측", "고정식 720×480 야간 영상", "83회차, 차량 2,111대"],
    ["1080p 고정", "경부선 서초 등 고해상 CCTV", "30장, 차량 176대"],
])

B.p(p_h2, "2.2 판정 규칙")
B.p(p_plain, "차량 상자 하단 45%만 잘라 후보 픽셀을 셉니다. 흰색이나 빨간색 픽셀이 3개 이상이면 ON, 0~2개면 OFF입니다.")
B.p(p_plain, "가로등이나 차선 도색 같은 고정 광원은 배경값으로 걸러냅니다. 화질이 나빠 판단이 어려우면 UNKNOWN으로 남깁니다. 낮은 화질의 추정을 통계에 섞으면 수치가 실제보다 "
             "좋아 보이기 때문입니다.")
B.table([
    ["구분", "기준", "설명"],
    ["보는 영역", "차량 상자 하단 45%", "등화가 붙는 위치만 자릅니다"],
    ["흰색 후보", "V≥190 & S≥40 또는 V≥235", "전조등과 번호판 조명"],
    ["빨간 후보", "R≥130 & R−max(G,B)≥20", "후미등(처음 기준은 R≥175·Rd≥40)"],
    ["개수 기준", "3픽셀 이상이면 ON", "1~2픽셀은 잡음과 구분되지 않습니다"],
    ["국소 대비", "7×7 대비 22 이상", "주변 차체보다 밝은 픽셀만 인정"],
])

B.p(p_h2, "2.3 비교한 모델")
B.p(p_plain, "판정 방식을 네 가지로 만들어 같은 조건에서 비교하였습니다. 최종 판정은 학습이 필요 없는 규칙으로 정하였습니다.")
B.table([
    ["모델", "하는 일", "학습 자료"],
    ["YOLOv8n (COCO)", "차량 검출", "COCO 사전학습"],
    ["CNN", "크롭의 점등 확률", "실차 대응쌍 103쌍"],
    ["대비 모델", "주변 차체와의 대비 8특징", "같은 103쌍"],
    ["스택", "CNN과 대비 확률 결합", "학습 분할"],
    ["램프 검출기", "램프 자체 검출(근접 조건)", "램프 라벨"],
    ["규칙 G (최종)", "후보 픽셀 세기, 학습 없음", "문턱만 재보정"],
])

B.p(p_h2, "2.4 절차")
B.figure(FIGS + r"\fig1_pipeline.png", "그림 1. 분석 절차", 12.0)

B.p(p_h1, "3. 결과")
B.p(p_h2, "3.1 모델 비교")
B.p(p_plain, "자연 장면에서는 CNN 0.920, 스택 0.931로 규칙 0.479보다 높았습니다.")
B.p(p_plain, "램프만 바꾼 통제쌍에서는 셋 다 0.60으로 떨어졌습니다. 켜진 차를 켜졌다고 맞힌 비율은 CNN 0.20, 규칙 0.55, "
             "대비 모델 0.60이었습니다.")
B.table([
    ["모델", "대응쌍 / 통제쌍", "통제쌍 점등 정확도"],
    ["규칙(처음 문턱)", "0.479 / 0.725", "0.55"],
    ["CNN", "0.920 / 0.600", "0.20"],
    ["대비 모델", "0.771 / 0.750", "0.60"],
    ["스택", "0.931 / 0.600", "0.20"],
])

B.p(p_h2, "3.2 실제 야간 적용")
B.p(p_plain, "차량 2,111대를 검출하였고, 차량이 없는 빈 영역 5,709곳에서 오발은 없었습니다.")
B.p(p_plain, "OFF 후보 28건을 확인한 결과 실제 미점등은 0건이었습니다. 추적 217대를 포함해 전수 확인하여도 0건이었고, "
             "유행률의 95% 상한은 0.14%입니다.")
B.figure(FIGS + r"\fig6_its_example.jpg", "그림 2. 실제 ITS 야간 영상 적용 예시", 13.0)

B.p(p_h2, "3.3 판정 가능 비율")
B.p(p_plain, "차량 폭 60px 이상을 기준으로 하면 판정 가능 차량은 4~9%입니다.")
B.p(p_plain, "카메라 13대의 점등 근거율은 0.27에서 0.94로 벌어졌습니다. 판교분기점 19시가 55%로 가장 높았습니다.")
B.figure(FIGS + r"\fig12_heatmap.png", "그림 3. 시간대와 카메라별 판정 가능 비율(%)", 9.5)

B.p(p_h2, "3.4 판정이 되지 않는 이유")
B.p(p_plain, "원인 후보 다섯 가지를 세우고 하나씩 실험으로 제외하였습니다. 어느 것도 성적을 바꾸지 못했습니다.")
B.table([
    ["가설", "실험과 결과", "판정"],
    ["상자가 작다", "1.0→1.5배 확장: 0.573→0.570", "기각"],
    ["상자가 어긋났다", "최적 평행이동 9개: 0.573→0.606", "기각"],
    ["모델이 약하다", "ExDark 검출기 mAP50 0.765, 실제 사람 0건", "기각"],
    ["해상도가 낮다", "1080p: 폭 35→67px, 근거 11→13px", "기각"],
    ["프레임이 부족하다", "2fps 0.027→0.014, 5fps 0.043→0.043", "부분"],
    ["문턱이 높다", "격자 탐색 후 0.532→0.749", "채택"],
])
B.p(p_plain, "남은 것은 후미등 증거의 크기(11~13픽셀)와 판정 문턱이었습니다. 밝기를 0.45배로 낮춘 조건에서도 검출 차이는 "
             "0.02 안쪽이었습니다. 어두움 자체보다 화면에 몇 픽셀만 찍히는 점이 문제였습니다.")

B.p(p_h2, "3.5 문턱 재보정")
B.p(p_plain, "문턱을 격자로 탐색해 다시 맞추었습니다. 세 표본에서 같은 방향으로 올랐습니다.")
B.table([
    ["표본", "처음 문턱", "다시 맞춘 뒤"],
    ["이 밤 회차(527장)", "0.532", "0.749"],
    ["이전 캡처(968장)", "0.706", "0.807"],
    ["통제쌍 점등(60쌍)", "0.733", "0.917"],
])
B.p(p_plain, "대신 빈 영역 오발이 0.019에서 0.027로 늘었습니다. 3프레임 확정을 붙이면 0.014로 내려갑니다.")

B.p(p_h2, "3.6 추가로 시도한 것")
B.p(p_plain, "문턱 개수를 1픽셀까지 낮추면 재현율이 0.796으로 오르지만 오발이 3.36%로 늘었습니다.")
B.p(p_plain, "후보 픽셀의 색을 차체 색과 비교하는 조건은 재현율이 0.521~0.607로 떨어져 채택하지 않았습니다.")
B.p(p_plain, "합성 차량을 실제 프레임에 얹어 학습시키는 방법도 시도하였으나, 실제 영상에서는 사람조차 검출되지 "
             "않았습니다(mAP50 0.765 → 0건).")

B.p(p_h1, "4. 결론 및 제언")
B.p(p_plain, "720×480 야간 CCTV에서 등화 판정은 조건부로만 가능합니다. 판정 가능 차량은 4~9%였습니다.")
B.p(p_plain, "판정이 되지 않는 이유는 모델이 아니라 후미등 증거의 크기와 문턱이었습니다. 문턱 재보정으로 재현율 "
             "8~22%p를 회복하였습니다.")
B.p(p_plain, "다음 단계는 거리를 줄인 조건에서 재현율을 다시 재는 것입니다. 최종 보고서 제출 전까지 ITS API로 수집을 "
             "계속하며, 재보정한 기준이 다른 카메라에서도 유지되는지 확인하겠습니다.")

B.p(p_h1, "5. 참고문헌")
for r in [
    "[1] Oh, G., & Lim, S. (2023). One-Stage Brake Light Status Detection Based on YOLOv8. Sensors, 23(17), 7436.",
    "[2] Chai, J., Mu, S., & Xu, S. (2024). TLD: A Vehicle Tail Light Signal Dataset and Benchmark. arXiv:2409.02508.",
    "[3] Moon, J., & Park, S. (2023). Robust visual detection of brake-lights in front for commercialized dashboard camera. PLOS ONE, 18(8), e0289700.",
    "[4] Seo, A., Woo, S., & Son, Y. (2024). Enhanced Vision-Based Taillight Signal Recognition for Analyzing Forward Vehicle Behavior. Sensors, 24(16), 5162.",
    "[5] Li, M., et al. (2024). Improved Taillight Detection Model for Intelligent Vehicle Lane-Change Decision-Making Based on YOLOv8. World Electric Vehicle Journal, 15(8), 369.",
    "[6] 도로교통법 제37조(차와 노면전차의 등화), 도로교통법 시행령 제19조·제93조 및 별표 8.",
    "[7] 한국도로교통공단 TAAS, 주야별 교통사고 통계(2025).",
    "데이터: ITS 국가교통정보센터 Open API  /  도구: Python · OpenCV · PyTorch · Ultralytics",
]:
    B.p(p_ref, r)

B.p(p_h1, "부록. 사용 환경과 산출물")
B.table([
    ["항목", "내용", "비고"],
    ["실행 환경", "Python 3.12, OpenCV 5.1, PyTorch 2.15", "CPU 0.3초/프레임"],
    ["차량 검출", "yolov8n.pt (COCO)", "960 입력 ONNX도 사용"],
    ["점등 CNN", "models/lamp_cnn_best.pt", "대응쌍 103쌍 학습"],
    ["램프 검출기", "models/lamp_det.pt, lamp_det.onnx", "램프 라벨 학습"],
    ["결과 파일", "results/rule_G.json, k_sweep.json, hue_gate.json", "재현용"],
    ["코드", "src/rule_G.py, k_sweep.py, hue_gate.py", "저장소 공개"],
    ["개인정보", "번호판 높이 3~5픽셀, 판독 불가", "원본 영상 미보관"],
])

B.p(p_plain, "2026.   12.   09.")
B.p(p_plain, "제출자 : 이건                                    (인)")

doc.save(OUT)
print("saved", OUT)
