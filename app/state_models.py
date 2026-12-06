"""프로그램용 상태 모델: 규칙 / CNN / 대비(contrast) / 스택(stack)

torch 없이 동작하도록 CNN 은 ONNX, 대비 모델은 로지스틱 계수 JSON, 스택은 2입력 로지스틱 JSON을 쓴다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class ContrastState:
    """차체 대비 등화 대비 특징 → 로지스틱 p_on (밝기 불변)."""

    FEATS = ("red_contrast", "white_contrast", "lamp_share", "lamp_count",
             "lower_bias", "compact", "red_white_ratio", "max_area_ratio")

    def __init__(self, path=None):
        p = Path(path) if path else MODELS / "lamp_contrast_model.json"
        m = json.loads(p.read_text(encoding="utf-8"))
        self.w = np.array(m["w"], dtype=np.float64)
        self.mu = np.array(m["mu"], dtype=np.float64)
        self.sd = np.array(m["sd"], dtype=np.float64)

    def p_on(self, crop):
        from lamp_contrast_model import contrast_features, to_vec
        f = contrast_features(crop)
        if f is None:
            return 0.5
        z = (to_vec(f) - self.mu) / self.sd
        z = np.append(z, 1.0)
        return float(_sigmoid(z @ self.w))


class StackState:
    """CNN p_on + 대비 p_on → 2입력 로지스틱."""

    def __init__(self, path=None):
        p = Path(path) if path else MODELS / "lamp_stack_model.json"
        m = json.loads(p.read_text(encoding="utf-8"))
        self.w = np.array(m["w"], dtype=np.float64)
        self.mu = np.array(m["mu"], dtype=np.float64)
        self.sd = np.array(m["sd"], dtype=np.float64)

    def p_on(self, p_cnn, p_contrast):
        def lg(p):
            p = min(max(p, 1e-4), 1 - 1e-4)
            return np.log(p / (1 - p))
        z = (np.array([lg(p_cnn), lg(p_contrast)]) - self.mu) / self.sd
        z = np.append(z, 1.0)
        return float(_sigmoid(z @ self.w))


def state_from_prob(p, on_th=0.60, off_th=0.35):
    if p >= on_th:
        return "on"
    if p <= off_th:
        return "off"
    return "unknown"
