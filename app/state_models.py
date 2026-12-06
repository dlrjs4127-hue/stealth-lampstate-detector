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


class ClipState:
    """CLIP ViT-B/32 비전 인코더 + 선형 프로브 (트랜스포머 특징).

    모델 파일이 없으면 조용히 비활성화된다(용량 352MB, 저장소에 커밋하지 않는다).
    경로 우선순위: 환경변수 CLIP_ONNX → D:\\Cache\\plate_models\\clip_vision.onnx
    """

    def __init__(self, onnx_path=None, probe_path=None):
        import os
        import onnxruntime as ort
        cand = [onnx_path, os.environ.get("CLIP_ONNX"), r"D:\Cache\plate_models\clip_vision.onnx"]
        self.path = next((c for c in cand if c and Path(c).exists()), None)
        self.ok = False
        if self.path is None:
            return
        m = json.loads((Path(probe_path) if probe_path else MODELS / "clip_stack_model.json").read_text(encoding="utf-8"))
        pr = m["probe"]
        self.w = np.array(pr["w"], dtype=np.float64)
        self.mu = np.array(pr["mu"], dtype=np.float64)
        self.sd = np.array(pr["sd"], dtype=np.float64)
        so = ort.SessionOptions(); so.log_severity_level = 3
        self.sess = ort.InferenceSession(self.path, sess_options=so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.ok = True

    def p_on(self, crop):
        if not self.ok or crop is None or crop.size == 0:
            return 0.5
        import cv2
        mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
        x = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - mean) / std).transpose(2, 0, 1)[None]
        feat = np.asarray(self.sess.run(None, {self.inp: x})[0]).reshape(1, -1)
        z = (feat[0] - self.mu) / self.sd
        z = np.append(z, 1.0)
        return float(_sigmoid(z @ self.w))
