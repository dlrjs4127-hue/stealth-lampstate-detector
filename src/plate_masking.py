"""번호판 검출 기반 마스킹 (모델 + 보수적 밴드)

실측(2026-12-06, plate_model_compare.json)
  - ITS 720×480 8프레임: korean_v1 3건, yolov8n 1건, yolov11n 1건 검출
  - 근접 야간 주행영상 6프레임: korean_v1 0건, yolov8n 0건, yolov11n 1건
  → 현 데이터에서는 검출률이 낮다. 검출에만 의존하면 마스킹이 뚫린다.

설계
  1) 번호판 검출 모델(기본 korean_v1, 416px)로 후보를 찾아 픽셀화한다.
  2) 검출이 없으면 '보수적 밴드'로 차량 크롭 하단 중앙 영역을 픽셀화한다(저장 산출물에만).
  3) 분석(판정)에는 원본 크롭을 쓰고, 저장·공유용 이미지에만 마스킹을 적용한다.
     → 개인정보는 가리고, 등화 증거는 손상시키지 않는다.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import privacy as PV

MODEL_CANDIDATES = [
    Path(r"D:\Cache\plate_models\plate_kr_v1.onnx"),
    Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector\models\plate_detector_640.onnx"),
]


class PlateDetector:
    """ONNX 번호판 검출기(모델별 입력 크기 자동 사용)."""

    def __init__(self, path=None, conf=0.25):
        import onnxruntime as ort
        self.path = Path(path) if path else next((p for p in MODEL_CANDIDATES if p.exists()), None)
        self.ok = False
        if self.path is None:
            return
        so = ort.SessionOptions(); so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(self.path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        self.imgsz = shape[2] if isinstance(shape[2], int) else 640
        self.conf = conf
        self.ok = True

    def _prep(self, img):
        h, w = img.shape[:2]
        s = self.imgsz / max(h, w)
        nh, nw = max(8, int(round(h * s))), max(8, int(round(w * s)))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        dy, dx = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[dy:dy + nh, dx:dx + nw] = r
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return x, s, dx, dy

    def __call__(self, img):
        if not self.ok or img is None or img.size == 0:
            return []
        x, s, dx, dy = self._prep(img)
        out = np.squeeze(self.sess.run(None, {self.inp: x})[0])
        if out.ndim != 2:
            return []
        if out.shape[0] < out.shape[1]:
            out = out.T
        boxes, scores = out[:, :4], out[:, 4:].max(axis=1)
        keep = scores >= self.conf
        if not keep.any():
            return []
        boxes, scores = boxes[keep], scores[keep]
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
        idx = cv2.dnn.NMSBoxes(xyxy.tolist(), scores.tolist(), self.conf, 0.45)
        H, W = img.shape[:2]
        res = []
        for i in np.array(idx).flatten():
            x1, y1, x2, y2 = xyxy[i]
            x1 = int(np.clip((x1 - dx) / s, 0, W - 1)); x2 = int(np.clip((x2 - dx) / s, 0, W - 1))
            y1 = int(np.clip((y1 - dy) / s, 0, H - 1)); y2 = int(np.clip((y2 - dy) / s, 0, H - 1))
            if x2 - x1 < 6 or y2 - y1 < 3:
                continue
            res.append({"box": [x1, y1, x2, y2], "score": float(scores[i])})
        return res


def band_boxes(img):
    """검출 실패 시 보수적으로 가릴 하단 중앙 영역(차량 크롭 기준)."""
    h, w = img.shape[:2]
    bw = int(w * 0.46)
    bh = int(h * 0.20)
    x0 = (w - bw) // 2
    y0 = int(h * 0.68)
    return [(x0, y0, bw, bh)]


def protect(img, detector=None, conservative=True, mode="pixelate"):
    """마스킹된 이미지와 통계를 반환한다.

    boxes 는 (x, y, w, h) 형식으로 통일한다.
    """
    if img is None or img.size == 0:
        return img, {"plates": 0, "band": False}
    boxes = []
    if detector is not None and getattr(detector, "ok", False):
        for d in detector(img):
            x1, y1, x2, y2 = d["box"]
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    used_band = False
    if not boxes and conservative:
        boxes = band_boxes(img)
        used_band = True
    out = PV.mask_regions(img, boxes, mode=mode) if boxes else img
    return out, {"plates": 0 if used_band else len(boxes), "band": used_band}


if __name__ == "__main__":
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
    from stealth_lamp_watch import OnnxDetector  # noqa: F401
    det = PlateDetector()
    print("model", det.path, "imgsz", det.imgsz if det.ok else None)
