"""5.48 문턱 재보정 — 후미등을 잡도록 고친 최종 규칙 G (night_report가 호출)."""
import json
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")


def recalib_blocks() -> list:
    p = ROOT / "results" / "rule_G.json"
    n = ROOT / "results" / "rule_G_night.json"
    q = ROOT / "results" / "threshold_roc.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    A, B = d["A_prev_captures"], d["B_paired_synthetic"]
    N = json.loads(n.read_text(encoding="utf-8")) if n.exists() else None

    top = ""
    if q.exists():
        r = json.loads(q.read_text(encoding="utf-8"))
        cur = r["current_rule"]
        best = [x for x in r["top"] if (x["T1"], x["T2"]) == (190, 235)][0]
        top = (f"현재 문턱(백색 190/235, 적색 175·차이 40)에서 재현 {cur['recall']:.3f}·오발 {cur['fire']:.3f}였고, "
               f"적색을 130·차이 20으로 낮추면 재현 {best['recall']:.3f}·오발 {best['fire']:.3f}가 됐다. "
               f"백색 문턱은 그대로 두고 적색만 내려도 효과가 거의 전부 나온다.")

    rows = []
    if N:
        rows.append(["이 밤 회차(527장·차량 1,661대)", f"{N['single']['v1']['rate']:.3f}",
                     f"{N['single']['F']['rate']:.3f}", f"{N['single']['G']['rate']:.3f}",
                     f"{N['conf3']['G']['rate']:.3f}"])
    rows += [
        ["이전 캡처 3주치(968장·1,035대)", f"{A['v1']:.3f}", f"{A['F']:.3f}", f"{A['G']:.3f}", "미측정"],
        ["짝 대조 A(점등) 판정", "-", f"{B['F']['on_recall']:.3f}", f"{B['G']['on_recall']:.3f}", "-"],
        ["짝 대조 B(미점등) 판정", "-", f"{B['F']['off_recall']:.3f}", f"{B['G']['off_recall']:.3f}", "-"],
    ]
    if N:
        rows.append(["이 밤 빈 영역 오발(3,006표본)", "-", f"{N['neg']['F']['rate']:.3f}",
                     f"{N['neg']['G']['rate']:.3f}", f"{N['neg']['G_conf']['rate']:.3f}"])

    blocks = [
        ("h2", "5.48 데이터를 늘리지 않고 고친 것 — 후미등 문턱 재보정(최종 규칙 G)"),
        ("p", "5.44~5.47에서 미검출 20~30%를 두고 크기(5.44), 상자 크기(5.46), 상자 위치(정렬)를 차례로 "
              "시험했고 전부 기각됐다. 남은 차이는 램프의 밝기였다. 우리 규칙은 전조등 기준으로 만들어졌다. "
              "백색·포화(V≥190 & S≥40, V≥235)에 적색은 R≥175 & R−max(G,B)≥40으로 잡았다. 그런데 야간 CCTV에서 "
              "멀어지는 차는 전조등이 보이지 않고 후미등만 보이는데, 후미등은 전조등보다 훨씬 어둡다. 즉 "
              "‘점등인데 근거가 없다’의 상당 부분은 차가 어두워서가 아니라 **후미등을 잡는 문턱이 높아서** "
              "생겼다."),
        ("p", "그래서 문턱을 데이터로 다시 골랐다. 백색 3수준·적색 3수준·색차 3수준을 격자로 돌려(81조합) "
              "재현율과 빈 영역 오발률을 동시에 쟀다. " + top),
        ("p", "재보정 규칙 G는 구조가 F와 같다. 하단 45% 밴드, 정적 배경 150 이상 제외, 7×7 국소 대비 22 "
              "이상, 3픽셀 문턱 모두 그대로다. 바뀐 것은 적색 판정 한 줄이다(R≥175 & Rd≥40 → R≥130 & Rd≥20). "
              "그래서 새 모델도, 새 데이터도 필요 없다."),
        ("table", "표 62. 규칙 G 검증(같은 처리 조건, 세 표본)",
         ["표본 · 지표", "v1(원 규칙)", "F", "G(재보정)", "G+3프레임 확정"], rows),
        ("p", "세 표본이 같은 방향을 가리킨다. 이 밤 회차에서 점등 근거율이 "
              f"{N['single']['F']['rate']:.3f}에서 {N['single']['G']['rate']:.3f}로(+"
              f"{100 * (N['single']['G']['rate'] - N['single']['F']['rate']):.0f}%p), 튜닝에 쓰지 않은 3주치에서 "
              f"{A['F']:.3f}에서 {A['G']:.3f}로(+{100 * (A['G'] - A['F']):.0f}%p), 짝 대조의 점등 대조군에서 "
              f"{B['F']['on_recall']:.3f}에서 {B['G']['on_recall']:.3f}로(+"
              f"{100 * (B['G']['on_recall'] - B['F']['on_recall']):.0f}%p) 올랐다. 반대로 미점등 판정은 "
              f"{B['G']['off_recall']:.3f}로 그대로다. 등화를 끈 차를 점등으로 오판하는 위양성은 늘지 않았다."),
    ]
    if N:
        gsingle = N["neg"]["G"]["rate"]
        gconf = N["neg"]["G_conf"]["rate"]
        blocks += [
            ("p", f"대가는 오발이다. 이 밤 회차의 빈 영역 오발률이 {N['neg']['F']['rate']:.3f}에서 "
                  f"{gsingle:.3f}로 {100 * (gsingle - N['neg']['F']['rate']):.1f}%p, 3주치에서 "
                  f"{A['neg_fire_F']:.3f}에서 {A['neg_fire_G']:.3f}로 {100 * (A['neg_fire_G'] - A['neg_fire_F']):.1f}%p "
                  f"늘었다. 이 교환은 시간 축으로 되돌린다. 같은 카메라 연속 3프레임 중 2프레임 이상 근거가 "
                  f"나올 때만 점등으로 확정하면 오발이 {gsingle:.3f}에서 {gconf:.3f}로 절반 아래로 내려간다. "
                  f"그 대신 점등 확정률이 {N['single']['G']['rate']:.3f}에서 {N['conf3']['G']['rate']:.3f}로 "
                  f"{100 * (N['conf3']['G']['rate'] - N['single']['G']['rate']):.0f}%p 떨어진다. 프레임 간격이 "
                  f"수 초라 차가 화면을 벗어나거나 다른 차에 가리기 때문이다."),
            ("p", "즉 운영에서는 두 모드를 나눠 쓰는 게 맞다. 단일 프레임은 후보를 넓게 잡는 용도(재현 우선, "
                  "G), 확정·알림은 3프레임 다수결(오발 우선). 이 둘을 한 규칙으로 합치려면 문턱을 더 만질 게 "
                  "아니라 프레임 간격을 줄여야 하고, 그건 초당 프레임을 더 받을 수 있는 스트림이 있어야 한다."),
            ("p", "이 절의 의미는 ‘데이터가 모자라서 못 한다’가 아니라는 점이다. 표본은 그대로 두고 판정 규칙 "
                  "한 줄을 데이터로 다시 고른 것만으로 미검출 10~22%p가 회복됐다. 남은 병목은 순서가 분명하다. "
                  "① 3프레임 간격(수 초)을 줄이려면 초당 프레임이 필요하고, ITS Open API는 cctvType으로 실시간 "
                  "스트리밍(HLS)과 동영상(mp4)을 함께 제공하므로 스트림을 받으면 해결된다. 현재는 인증키가 "
                  "401로 거부되어(2026-12-08 22:30 이후) 재발급 전까지 수집이 멈춘 상태다. ② 해상도를 올리면 "
                  "해상도만 올려서는 근거 픽셀이 늘지 않으므로(5.49) 거리를 줄이거나 노출을 맞추는 쪽이 실효가 있다. ③ 그 뒤에도 남는 "
                  "가림·반사판 문제는 차량 추적과 결합해 다뤄야 한다."),
        ]
    return blocks
