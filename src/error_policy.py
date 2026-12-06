"""오인식·미인식 대응 정책 (Error & Abstention Policy)

원칙
  1) 확정(CONFIRM)은 조건을 모두 만족할 때만 낸다. 조건이 하나라도 빠지면 확정하지 않는다.
  2) '모른다'와 '정상'을 구분한다. 증거가 없으면 OFF가 아니라 보류(HOLD)다.
  3) 사람이 봐야 하는 것은 REVIEW 큐로 보낸다(근거·사유 코드와 함께).
  4) 차량이 아니거나 카메라가 고장이면 판정 대상에서 빼고 운영에 알린다(REJECT/ALERT_OPS).
  5) 모든 판정에는 사유 코드가 남는다(감사·재학습용).

사유 코드
  R1 too_far            차량 폭 < 판정 임계(60px) — 등화 픽셀 부족
  R2 blurred            크롭 선명도 부족
  R3 overexposed        크롭 과노출(플레어)
  R4 too_dark           크롭이 너무 어두움
  R5 ambiguous_prob     모델 확률이 중간대(0.35~0.60)
  R6 no_lamp_evidence   등화 증거 자체가 없음(대비 채널도 낮음)
  R7 unstable_track     추적이 끊겨 지속성 확인 불가
  R8 not_vehicle        검출 신뢰도 낮음 또는 종횡비 이상
  R9 camera_issue       프레임이 검거나 멈춤

행동
  CONFIRM_ON / CONFIRM_OFF   확정(사람 검토 없이 사용 가능)
  REVIEW                     사람 검토 큐로
  HOLD                       보류(다음 프레임·근접 시점에서 재시도)
  REJECT                     판정 대상 아님(차량 아님)
  ALERT_OPS                  카메라 점검 필요
"""
from __future__ import annotations

from dataclasses import dataclass, field

# 정책 임계값
MIN_W = 60                 # 판정 최소 차량 폭(px)
MIN_DET_CONF = 0.50        # 확정에 필요한 검출 신뢰도
MIN_TRACK_HITS = 2         # 확정에 필요한 추적 관측 횟수
P_CONFIRM_OFF = 0.35       # 이하이면 OFF 확정 후보
P_CONFIRM_ON = 0.60        # 이상이면 ON 확정 후보
AGREE_MARGIN = 0.10        # 두 모델 확률 차이가 이보다 크면 불일치로 본다

REASON_TEXT = {
    "R1": "차량이 작아 등화를 분해할 수 없음",
    "R2": "크롭이 흐림",
    "R3": "과노출(플레어)",
    "R4": "너무 어두움",
    "R5": "모델 확률이 중간대",
    "R6": "등화 증거 없음",
    "R7": "추적 불안정(지속성 미확인)",
    "R8": "차량으로 보기 어려움",
    "R9": "카메라 이상(검은 화면·정지)",
}


@dataclass
class PolicyConfig:
    min_width: int = MIN_W
    min_det_conf: float = MIN_DET_CONF
    min_track_hits: int = MIN_TRACK_HITS
    p_off: float = P_CONFIRM_OFF
    p_on: float = P_CONFIRM_ON
    agree_margin: float = AGREE_MARGIN


@dataclass
class Decision:
    action: str
    reasons: list = field(default_factory=list)
    note: str = ""

    def as_dict(self):
        return {"action": self.action, "reasons": self.reasons,
                "note": self.note,
                "reason_text": [REASON_TEXT.get(r, r) for r in self.reasons]}


def _quality_reasons(feat, box_w, cfg):
    out = []
    if feat is None:
        out.append("R4")
        return out
    if box_w < cfg.min_width:
        out.append("R1")
    if feat["sharp"] < 3.0:
        out.append("R2")
    if feat["bright_frac"] > 0.35:
        out.append("R3")
    if feat["mean_v"] < 18:
        out.append("R4")
    return out


def decide(feat, box_w, det_conf, state, p_stack=None, p_contrast=None, track_hits=1,
           frame_ok=True, cfg=PolicyConfig()):
    """한 검출에 대한 정책 판정.

    순서: 카메라 이상 → 차량 아님 → 크기(보류) → 화질(검토) → 확률 중간대(검토)
          → 추적 지속성(보류) → 모델 일치 → 확정
    """
    if not frame_ok:
        return Decision("ALERT_OPS", ["R9"], "프레임 품질 이상")

    # 차량이 아닐 가능성: 신뢰도 극히 낮거나 종횡비가 차량 형태가 아님
    if feat is not None:
        h, w = feat.get("h", 0), feat.get("w", 1)
        aspect = h / max(1, w)
        if det_conf < 0.30 or aspect > 3.2 or aspect < 0.55:
            return Decision("REJECT", ["R8"], "차량 형태·신뢰도 미달")
    if box_w < 12:
        return Decision("REJECT", ["R8"], "비정상 크기")

    q = _quality_reasons(feat, box_w, cfg)
    hard = [r for r in q if r in ("R1", "R4")]
    soft = [r for r in q if r in ("R2", "R3")]

    # 등화를 분해할 수 없을 만큼 작으면 확정 금지 → 보류(다음 프레임/근접 시점 재시도)
    if "R1" in hard:
        return Decision("HOLD", hard + soft, "근접 프레임·다른 시점에서 재시도")
    if hard:
        return Decision("REVIEW", hard + soft, "화질 문제로 확정 불가")

    probs = [p for p in (p_stack, p_contrast) if p is not None]
    if probs and all(0.35 < p < 0.60 for p in probs):
        return Decision("REVIEW", ["R5"] + soft, "확률 중간대")
    if state == "unknown":
        return Decision("REVIEW", ["R5"] + soft, "모델 판정 보류")

    if det_conf < cfg.min_det_conf:
        return Decision("REVIEW", ["R8"] + soft, "검출 신뢰도 낮음(사람 확인)")

    if track_hits < cfg.min_track_hits:
        return Decision("HOLD", ["R7"] + soft, "지속성 확인 후 재판정")

    if state == "on":
        if p_stack is not None and p_stack < cfg.p_on:
            return Decision("REVIEW", ["R5"], "ON 확정 기준 미달")
        return Decision("CONFIRM_ON", soft, "")
    if state == "off":
        if p_stack is not None and p_stack > cfg.p_off:
            return Decision("REVIEW", ["R5"], "OFF 확정 기준 미달")
        if p_contrast is not None and p_contrast > cfg.p_on:
            return Decision("REVIEW", ["R6"], "대비 채널이 등화를 봄(OFF 불일치)")
        return Decision("CONFIRM_OFF", soft, "")
    return Decision("REVIEW", ["R6"], "판정 불가")


def summarize(decisions):
    from collections import Counter
    c = Counter(d.action for d in decisions)
    rc = Counter(r for d in decisions for r in d.reasons)
    return {"actions": dict(c), "reasons": dict(rc), "total": len(decisions)}
