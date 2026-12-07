"""스텔스(무등화) 차량 감시 프로그램 — 최종 실행본

교수님 피드백(2026-11-30) ①"자동차를 검출하고 붉은 등이 켜졌는지 확인하는 알고리즘"을
실제로 돌려볼 수 있는 프로그램으로 만든 것. 학습 없이 동작하는 규칙 판정을 주 판정으로 두고,
학습 CNN은 선택적 보조(과검출 억제)로 쓴다.

구성
  1) 차량 검출 : 1클래스 vehicle 검출기(YOLO26n, 자체 학습) ONNX — torch 불필요
  2) 등화 판정 : lamp_features 규칙(붉은 후미등 / 흰 전조등 증거) → ON / OFF / UNKNOWN
  3) 보조 CNN   : 소형 CNN(96x96) ONNX — 규칙이 애매할 때만 참조(선택)
  4) 추적/이벤트: IoU 트래커 + EWMA + 히스테리시스로 '무등화 지속' 이벤트 확정(중복 억제)
  5) 산출물     : annotated/ 이미지(또는 mp4), events.jsonl, summary.json, report.html

실행 예
  python app/stealth_lamp_watch.py --input D:\\Cache\\its_night\\2026-12-06_0430 --view rear
  python app/stealth_lamp_watch.py --input D:\\Cache\\its_video\\clip.mp4 --view rear --fps 5
  python app/stealth_lamp_watch.py --input D:\\Cache\\its_night\\2026-12-06_0430 --no-cnn --out out_dir
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import lamp_features as L  # noqa: E402
from state_models import ContrastState, StackState, ClipState, state_from_prob  # noqa: E402
import error_policy as EP  # noqa: E402
import privacy as PV  # noqa: E402
from plate_masking import PlateDetector, protect as plate_protect  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
PARAMS = dict(L.DEFAULT_PARAMS)
STATE_COLORS = {"on": (80, 200, 80), "off": (60, 60, 230), "unknown": (60, 200, 230)}


# --------------------------------------------------------------------------- 검출기
class OnnxDetector:
    """YOLO 계열 ONNX 검출기 (letterbox + NMS). 클래스는 'vehicle' 단일 가정."""

    def __init__(self, path, imgsz=960, conf=0.30, iou=0.45):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        self.imgsz = imgsz if imgsz else (shape[2] if isinstance(shape[2], int) else 960)
        self.conf, self.iou = conf, iou

    def letterbox(self, img):
        h, w = img.shape[:2]
        s = self.imgsz / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        dy, dx = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[dy:dy + nh, dx:dx + nw] = r
        return canvas, s, dx, dy

    def __call__(self, img, max_det=100):
        canvas, s, dx, dy = self.letterbox(img)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: x})[0]
        p = np.squeeze(out)
        if p.ndim != 2:
            return []
        if p.shape[0] < p.shape[1]:          # (4+nc, N) → (N, 4+nc)
            p = p.T
        boxes = p[:, :4]
        ncls = p.shape[1] - 4
        if ncls >= 80:                      # COCO 사전학습: 차량 클래스만(2,3,5,7)
            scores = p[:, 4 + 2], p[:, 4 + 3], p[:, 4 + 5], p[:, 4 + 7]
            scores = np.max(np.stack(scores, 1), 1)
        else:
            scores = p[:, 4:].max(axis=1)
        keep = scores >= self.conf
        if not keep.any():
            return []
        boxes, scores = boxes[keep], scores[keep]
        xywh = boxes.copy()
        boxes_xyxy = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                               xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
        idx = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), scores.tolist(), self.conf, self.iou)
        dets = []
        H, W = img.shape[:2]
        for i in np.array(idx).flatten()[:max_det]:
            x1, y1, x2, y2 = boxes_xyxy[i]
            x1 = int(np.clip((x1 - dx) / s, 0, W - 1)); x2 = int(np.clip((x2 - dx) / s, 0, W - 1))
            y1 = int(np.clip((y1 - dy) / s, 0, H - 1)); y2 = int(np.clip((y2 - dy) / s, 0, H - 1))
            if x2 - x1 < 8 or y2 - y1 < 6:
                continue
            dets.append({"box": [x1, y1, x2, y2], "score": float(scores[i])})
        return dets


# --------------------------------------------------------------------------- 보조 CNN
class LampCNN:
    def __init__(self, path, size=96):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = size

    def p_on(self, crop):
        if crop is None or crop.size == 0:
            return 0.5
        x = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = x[:, :, ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1))[None]
        logit = float(np.squeeze(self.sess.run(None, {self.inp: x})[0]))
        return 1.0 / (1.0 + np.exp(-logit))


# --------------------------------------------------------------------------- 추적
class IoUTracker:
    def __init__(self, iou_th=0.30, max_age=3):
        self.tracks = {}
        self.next_id = 1
        self.iou_th, self.max_age = iou_th, max_age

    @staticmethod
    def iou(a, b):
        xa1, ya1, xa2, ya2 = a; xb1, yb1, xb2, yb2 = b
        ix = max(0, min(xa2, xb2) - max(xa1, xb1)); iy = max(0, min(ya2, yb2) - max(ya1, yb1))
        inter = ix * iy
        ua = (xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter
        return inter / ua if ua > 0 else 0.0

    def update(self, dets):
        for t in self.tracks.values():
            t["age"] += 1
        out = []
        for d in dets:
            best, best_iou = None, self.iou_th
            for tid, t in self.tracks.items():
                if t.get("matched"):
                    continue
                v = self.iou(d["box"], t["box"])
                if v > best_iou:
                    best, best_iou = tid, v
            if best is None:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {"box": d["box"], "age": 0, "hits": 1, "state": None,
                                    "ema": 0.5, "off_count": 0, "alerted": False}
            else:
                tid = best
                self.tracks[tid].update({"box": d["box"], "age": 0, "matched": True})
                self.tracks[tid]["hits"] += 1
            d["track_id"] = tid
            out.append(d)
        for d in dets:
            self.tracks[d["track_id"]].pop("matched", None)
        for tid in [k for k, t in self.tracks.items() if t["age"] > self.max_age]:
            self.tracks.pop(tid, None)
        return out


# --------------------------------------------------------------------------- 이벤트 판정
@dataclass
class EventConfig:
    ema_alpha: float = 0.5
    off_count_to_alert: int = 2      # 연속 2프레임 무등화 확정 → 이벤트
    cooldown_frames: int = 8         # 같은 트랙 중복 알림 억제


class EventJudge:
    def __init__(self, cfg: EventConfig):
        self.cfg = cfg
        self.alerts = 0

    def update(self, track, state, score, frame_idx, camera):
        """트랙 상태 갱신 → 확정 이벤트 dict 또는 None"""
        a = self.cfg.ema_alpha
        track["ema"] = a * (1.0 if state == "off" else 0.0) + (1 - a) * track["ema"]
        if state == "off" and track["ema"] >= 0.5:
            track["off_count"] += 1
        elif state == "on":
            track["off_count"] = 0
            track["alerted"] = False
        if track["off_count"] >= self.cfg.off_count_to_alert and not track["alerted"]:
            track["alerted"] = True
            self.alerts += 1
            return {"camera": camera, "frame_index": int(frame_idx), "track_id": int(track.get("id", -1)),
                    "state": "off", "evidence": round(float(score), 3),
                    "box": [int(v) for v in track["box"]]}
        return None


# --------------------------------------------------------------------------- 메인 파이프라인
def gather_frames(inp: Path):
    if inp.is_file() and inp.suffix.lower() in IMG_EXT:
        return [inp], None
    if inp.is_file():
        return [], inp                     # 비디오 파일
    return sorted([p for p in inp.rglob("*") if p.suffix.lower() in IMG_EXT]), None


def run(args):
    inp = Path(args.input)
    frames, video = gather_frames(inp)
    out_dir = Path(args.out) if args.out else ROOT / "runs_out" / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    ann_dir = out_dir / "annotated"; ann_dir.mkdir(parents=True, exist_ok=True)

    global PARAMS
    # 카메라 프로필이 있으면 게이트·모델·시점 기본값을 덮어쓴다
    prof = {}
    if getattr(args, "profile", "") and Path(args.profile).exists():
        try:
            prof = json.loads(Path(args.profile).read_text(encoding="utf-8")).get(args.camera, {})
        except Exception:
            prof = {}
    if prof:
        args.min_judge_width = int(prof.get("min_judge_width", args.min_judge_width))
        args.state_model = prof.get("state_model", args.state_model)
        args.view = prof.get("view", args.view)
    PARAMS = dict(L.DEFAULT_PARAMS, min_judge_width=args.min_judge_width)
    det = OnnxDetector(args.detector, imgsz=args.imgsz, conf=args.conf) if args.detector else None
    cnn = None if args.no_cnn else LampCNN(args.lamp_cnn)
    try:
        contrast = ContrastState()
    except Exception:
        contrast = None
    try:
        stack = StackState()
    except Exception:
        stack = None
    plate_det = PlateDetector() if args.privacy else None
    EP.DEFAULT_CFG.allow_off_assert = bool(getattr(args, "allow_off", False))
    clip_state = ClipState() if args.state_model == "clip" else None
    tracker = IoUTracker()
    judge = EventJudge(EventConfig())
    events, frame_rows, lat, det_log = [], [], [], []
    policy_log, review_items = [], []
    review_dir = out_dir / "review"

    writer = None

    def handle(img, name, idx):
        t0 = time.time()
        dets = det(img) if det else []
        rows = []
        for d in dets:
            # 게이트는 패딩 전 원래 박스 폭으로 판정한다(패딩 때문에 임계가 희석되지 않도록)
            box_w = d["box"][2] - d["box"][0]
            det_score = float(d["score"])   # 검출기 신뢰도(규칙 증거 점수와 다름)
            crop = L.crop_with_pad(img, d["box"])
            f = L.lamp_features(crop)
            if f is not None:
                try:
                    from lamp_spot import spot_features
                    sp = spot_features(crop)
                    f['spot_on'] = bool(sp and sp['max_excess'] >= 35)
                    f['spot_excess'] = int(sp['max_excess']) if sp else 0
                except Exception:
                    f['spot_on'] = False
                fp_ok, fp_n, fp_v = L.front_lamp_pair(crop)
                if not fp_ok:
                    # 크롭 여백에 따라 점광이 잘리므로 조금 넓게 다시 확인한다
                    crop_w = L.crop_with_pad(img, d['box'], 0.25)
                    fp_ok2, fp_n2, fp_v2 = L.front_lamp_pair(crop_w)
                    fp_ok, fp_n = (fp_ok or fp_ok2), max(fp_n, fp_n2)
                f['front_pair'] = bool(fp_ok)
                f['front_pairs'] = int(fp_n)
            state, score, why = L.decide(f, view=args.view, p=PARAMS)
            _rule_state = state
            p_on = cnn.p_on(crop) if cnn is not None else None
            # 화면에서 등화를 분해할 수 없는 크기면 CNN으로도 뒤집지 않는다(판정 보류 유지)
            if args.min_judge_width and box_w < args.min_judge_width:
                why = "too_far_for_state"
                state = "unknown"
            if why in ("too_far_for_state", "crop_too_small"):
                p_on = cnn.p_on(crop) if cnn is not None else None
                d.update({"state": "unknown", "score": score, "reason": why, "p_on": p_on,
                          "feat": f})   # 정책이 크기(R1)를 판단할 수 있도록 특징을 남긴다
                rows.append(d)
                continue
            p_contrast = contrast.p_on(crop) if contrast is not None else None
            # 가드: 규칙이 강한 ON 증거(특히 정면 전조등)를 보면 OFF 확정을 막는다
            rule_on_strong = state_rule_on = False
            if f is not None:
                w_ev = f["white_hot_ratio"] / max(1e-6, PARAMS.get("white_hi", 0.02))
                r_ev = f["lower_red_ratio"] / max(1e-6, PARAMS.get("lower_red_hi", 0.006))
                rule_on_strong = (_rule_state == 'on') or (max(w_ev, r_ev) >= 1.0)
            if args.state_model == "auto":
                mean_v = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean()) if crop is not None and crop.size else 0.0
                if mean_v < 45 and cnn is not None:
                    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    m = float(g.mean()) + 1e-6
                    crop_bn = np.clip(crop.astype(np.float32) * (100.0 / m), 0, 255).astype(np.uint8)
                    p_bn = cnn.p_on(crop_bn)
                    state = state_from_prob(p_bn)
                    why = "auto_dark_cnn_bn"
                elif p_on is not None and p_contrast is not None:
                    p_stack = stack.p_on(p_on, p_contrast)
                    state = state_from_prob(p_stack)
                    why = "auto_stack"
                else:
                    why = "auto_fallback"
                d_extra = {}
            elif args.state_model == "consensus" and p_on is not None and p_contrast is not None:
                p_stack = stack.p_on(p_on, p_contrast)
                votes = (int(_rule_state == "on") + int(p_on >= 0.5)
                         + int(p_contrast >= 0.5) + int(p_stack >= 0.5))
                state = "on" if votes >= 3 else ("off" if votes <= 1 else "unknown")
                why = f"consensus_{votes}of4"
                d_extra = {"votes_on": votes, "p_stack": round(p_stack, 3)}
            elif args.state_model == "stack" and p_on is not None and p_contrast is not None:
                p_stack = stack.p_on(p_on, p_contrast)
                state = state_from_prob(p_stack)
                why = "stack"
                d_extra = {"p_stack": round(p_stack, 3)}
            elif args.state_model == "contrast" and p_contrast is not None:
                state = state_from_prob(p_contrast)
                why = "contrast"
                d_extra = {}
            elif args.state_model == "clip" and clip_state is not None and clip_state.ok:
                p_clip = clip_state.p_on(crop)
                state = state_from_prob(p_clip)
                why = "clip"
                d_extra = {"p_clip": round(p_clip, 3)}
            elif args.state_model == "cnn" and p_on is not None:
                state = state_from_prob(p_on)
                why = "cnn"
                d_extra = {}
            elif p_on is not None and args.combine != "rule":
                cnn_on = p_on >= 0.5
                rule_on = state == "on"
                d_extra = {}
                if args.combine == "cnn":
                    state = "on" if cnn_on else "off"; why = "cnn_only"
                elif args.combine == "or":
                    if rule_on or cnn_on:
                        state = "on"; why += "+or_cnn"
                    elif state == "unknown" and 0.4 <= p_on <= 0.6:
                        why += "+cnn_ambiguous"
                    else:
                        state = "off"
                elif args.combine == "and":
                    state = "on" if (rule_on and cnn_on) else "off"; why += "+and_cnn"
                elif args.combine == "rescue":
                    if state == "unknown":
                        state = "on" if p_on >= 0.6 else ("off" if p_on <= 0.4 else "unknown")
                        why += "+cnn_rescue"
            else:
                d_extra = {}
            if rule_on_strong and state == "off":
                state = "unknown"; why += "+rule_on_veto"
            d.update({"state": state, "score": score, "reason": why, "p_on": p_on, "feat": f,
                      "p_contrast": None if p_contrast is None else round(p_contrast, 3), **d_extra})
            rows.append(d)
        rows = tracker.update(rows)
        # 프레임 전체 품질(검은 화면·과노출) 확인
        g_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img is not None else None
        frame_ok = True if g_full is None else (float(g_full.mean()) > 8 and float(g_full.std()) > 4)
        for d in rows:
            tr = tracker.tracks[d["track_id"]]
            tr["id"] = d["track_id"]
            dec = EP.decide(d.get("feat"), d["box"][2] - d["box"][0], det_score,
                            d["state"], d.get("p_stack"), d.get("p_contrast"),
                            track_hits=int(tr.get("hits", 1)), frame_ok=frame_ok)
            d["action"] = dec.action
            d["reasons"] = dec.reasons
            policy_log.append({"frame_index": int(idx), "track_id": int(d["track_id"]),
                               "box": [int(v) for v in d["box"]], "state": d["state"],
                               "action": dec.action, "reasons": dec.reasons,
                               "score": round(float(d["score"]), 3),
                               "det_conf": round(det_score, 3),
                               "p_stack": d.get("p_stack"), "p_contrast": d.get("p_contrast")})
            det_log.append({"frame_index": int(idx), "track_id": int(d["track_id"]),
                            "box": [int(v) for v in d["box"]], "state": d["state"],
                            "action": dec.action, "score": d["score"],
                            "p_on": d.get("p_on"), "reason": d.get("reason")})
            if dec.action in ("REVIEW", "HOLD"):
                review_items.append({"frame_index": int(idx), "track_id": int(d["track_id"]),
                                     "box": [int(v) for v in d["box"]], "state": d["state"],
                                     "action": dec.action, "reasons": dec.reasons,
                                     "reason_text": [EP.REASON_TEXT.get(r, r) for r in dec.reasons],
                                     "p_stack": d.get("p_stack"), "p_contrast": d.get("p_contrast")})
            # 이벤트는 '확정된 무등화'만 승격한다
            eff_state = ("off" if dec.action == "CONFIRM_OFF"
                         else ("on" if dec.action in ("CONFIRM_ON", "CONFIRM_ON_B") else "unknown"))
            ev = judge.update(tr, eff_state, d["score"], idx, args.camera or out_dir.name)
            if ev:
                ev["time_s"] = round(idx / max(1, args.fps), 2)
                events.append(ev)
        for d in rows:
            x1, y1, x2, y2 = d["box"]
            col = STATE_COLORS[d["state"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            act = d.get("action", "")
            lab = f"{d['state'].upper()}/{act} {d['score']:.2f} id{d['track_id']}"
            cv2.putText(img, lab, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                        cv2.LINE_AA)
        dt = (time.time() - t0) * 1000
        lat.append(dt)
        cv2.putText(img, f"{name} | {len(rows)}veh | {dt:.0f}ms", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        frame_rows.append({"frame": name, "vehicles": len(rows),
                           "on": sum(r["state"] == "on" for r in rows),
                           "off": sum(r["state"] == "off" for r in rows),
                           "unknown": sum(r["state"] == "unknown" for r in rows),
                           "latency_ms": round(dt, 1)})
        return img

    if video is not None:
        cap = cv2.VideoCapture(str(video))
        fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 5
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), fourcc, fps, (w, h))
        idx = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if args.stride > 1 and idx % args.stride:
                idx += 1; continue
            img = handle(img, f"frame_{idx:05d}", idx)
            writer.write(img)
            idx += 1
        cap.release(); writer.release()
        n_units = idx
    else:
        if not frames:
            raise SystemExit(f"no frames/images in {inp}")
        for idx, p in enumerate(frames):
            img = L.read_image(p)
            if img is None:
                continue
            img = handle(img, p.stem, idx)
            if args.save_annotated:
                safe = f"{p.parent.name}__{p.stem}".replace("[", "").replace("]", "").replace(" ", "_")
                out_img = plate_protect(img, plate_det, conservative=False)[0] if args.privacy else img
                PV.write_jpeg(ann_dir / f"{safe}.jpg", out_img, quality=88)
        n_units = len(frames)

    total = len(frame_rows)
    summary = {
        "input": str(inp), "camera": args.camera or out_dir.name, "view": args.view,
        "detector": Path(args.detector).name if args.detector else None,
        "lamp_cnn": None if args.no_cnn else Path(args.lamp_cnn).name,
        "units": total, "vehicles": sum(r["vehicles"] for r in frame_rows),
        "on": sum(r["on"] for r in frame_rows), "off": sum(r["off"] for r in frame_rows),
        "unknown": sum(r["unknown"] for r in frame_rows),
        "events": len(events),
        "latency_mean_ms": round(float(np.mean(lat)), 1) if lat else 0,
        "latency_p90_ms": round(float(np.percentile(lat, 90)), 1) if lat else 0,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    pol = EP.summarize([EP.Decision(x["action"], x["reasons"]) for x in policy_log])
    summary["policy"] = pol
    summary["review_pending"] = sum(1 for x in review_items if x["action"] == "REVIEW")
    summary["hold"] = sum(1 for x in review_items if x["action"] == "HOLD")
    review_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for it in review_items[:200]:
        img = L.read_image(frames[it["frame_index"]]) if frames and it["frame_index"] < len(frames) else None
        if img is None:
            continue
        x1, y1, x2, y2 = it["box"]
        pad = int(0.3 * max(x2 - x1, y2 - y1))
        H, W = img.shape[:2]
        crop = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
        if crop.size == 0:
            continue
        saved += 1
        name = f"r{it['frame_index']:05d}_t{it['track_id']}.jpg"
        it["crop"] = f"review/{name}"
        if args.privacy:
            crop, st_p = plate_protect(crop, plate_det, conservative=True)
            it["plate_masked"] = st_p["plates"]
            it["band_masked"] = st_p["band"]
        PV.write_jpeg(review_dir / name, crop, quality=90)
    summary["privacy"] = {"plate_masking": bool(args.privacy),
                          "retention": PV.RETENTION, "policy": PV.POLICY_NOTE}
    (out_dir / "review_queue.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in review_items), encoding="utf-8")
    (out_dir / "policy_log.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in policy_log), encoding="utf-8")
    (out_dir / "detections.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in det_log), encoding="utf-8")
    (out_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    import csv as _csv
    with open(out_dir / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        wcsv = _csv.DictWriter(fh, fieldnames=list(frame_rows[0].keys()) if frame_rows else ["frame"])
        wcsv.writeheader(); wcsv.writerows(frame_rows)
    pol_a = summary.get("policy", {}).get("actions", {})
    md_lines = [
        f"# 판정 요약 — {summary['camera']}",
        "",
        f"- 입력: {summary['input']}",
        f"- 프레임 {summary['units']} · 검출 사례 {summary['vehicles']}",
        f"- 확정 ON {pol_a.get('CONFIRM_ON', 0)} · 확정 OFF {pol_a.get('CONFIRM_OFF', 0)} · "
        f"검토 {pol_a.get('REVIEW', 0)} · 보류 {pol_a.get('HOLD', 0)} · 거부 {pol_a.get('REJECT', 0)}",
        f"- 지연 평균 {summary['latency_mean_ms']}ms · p90 {summary['latency_p90_ms']}ms",
        f"- 모델: {args.state_model} · 관측 게이트 {args.min_judge_width}px · 번호판 마스킹 {'적용' if args.privacy else '미적용'}",
        "",
        "> 본 산출물은 연구·검토용 참고자료이며 법적 효력이 없다. 확정 판정도 사람 검토를 대체하지 않는다.",
        f"> {PV.retention_notice()}",
    ]
    (out_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "report.html").write_text(render_html(summary, events, frame_rows), encoding="utf-8")
    (out_dir / "review.html").write_text(render_review(summary, review_items, args.camera or out_dir.name),
                                          encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def render_review(summary, review_items, camera):
    """사람 검토 큐 페이지. 각 후보에 사유 코드와 크롭을 붙이고, 판정 버튼을 제공한다."""
    rows = []
    for it in review_items[:200]:
        crop = it.get("crop", "")
        reasons = ", ".join(it.get("reason_text") or it.get("reasons", []))
        rows.append(
            f'<div class="item" data-key="{it["frame_index"]}_{it["track_id"]}">'
            f'<img src="{crop}" alt="">'
            f'<div class="meta"><b>{it["action"]}</b> · {it["state"]} · stack={it.get("p_stack") if it.get("p_stack") is not None else "-"} · contrast={it.get("p_contrast") if it.get("p_contrast") is not None else "-"}'
            f'<br><span>{reasons}</span></div>'
            f'<div class="btns"><button onclick="mark(this, \'off\')">무등화</button>'
            f'<button onclick="mark(this, \'on\')">점등</button>'
            f'<button onclick="mark(this, \'skip\')">판정보류</button></div></div>')
    body = "".join(rows) or "<p>검토 대기 후보가 없습니다.</p>"
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>검토 큐 — {camera}</title>
<style>
body{{font-family:-apple-system,'Malgun Gothic',sans-serif;background:#0f1216;color:#e6edf3;margin:24px}}
h1{{font-size:18px}} .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}}
.item{{background:#171c22;border:1px solid #28313b;border-radius:10px;padding:10px}}
.item img{{width:100%;border-radius:6px;background:#000;min-height:70px}}
.meta{{font-size:11.5px;color:#8b98a5;margin:6px 0}} .meta b{{color:#e6edf3}}
.btns button{{margin-right:4px;font-size:11px;padding:4px 8px;border-radius:6px;border:1px solid #3d4b5a;background:#1f6feb;color:#fff;cursor:pointer}}
.done{{opacity:.45}} .cnt{{color:#8b98a5;font-size:12px}}
</style>
<h1>사람 검토 큐 · {camera}</h1>
<p class="cnt">검토 {summary.get('review_pending', 0)}건 · 보류 {summary.get('hold', 0)}건 ·
확정 ON {summary.get('policy', {}).get('actions', {}).get('CONFIRM_ON', 0)}건 ·
확정 OFF {summary.get('policy', {}).get('actions', {}).get('CONFIRM_OFF', 0)}건</p>
<div class="grid">{body}</div>
<script>
async function mark(btn, label){{
  const item = btn.closest('.item');
  const key = item.dataset.key;
  item.classList.add('done');
  try {{
    await fetch('/api/review', {{method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{key:key, label:label, camera:{camera!r}}})}});
  }} catch(e) {{}}
}}
</script></html>"""


def render_html(summary, events, frame_rows):
    rows = "".join(
        f"<tr><td>{r['frame']}</td><td>{r['vehicles']}</td><td>{r['on']}</td>"
        f"<td class='off'>{r['off']}</td><td>{r['unknown']}</td><td>{r['latency_ms']}</td></tr>"
        for r in frame_rows)
    ev = "".join(
        f"<tr><td>{e['frame_index']}</td><td>{e['track_id']}</td><td>{e['evidence']}</td>"
        f"<td>{e['box']}</td></tr>" for e in events) or "<tr><td colspan=4>이벤트 없음</td></tr>"
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>스텔스 차량 감시 리포트</title>
<style>
 body{{font-family:-apple-system,'Malgun Gothic',sans-serif;margin:32px;color:#111}}
 h1{{font-size:20px}} h2{{font-size:15px;margin-top:28px}}
 table{{border-collapse:collapse;font-size:12px;width:100%}}
 th,td{{border:1px solid #ddd;padding:4px 8px;text-align:right}}
 th{{background:#f4f4f6}} td:first-child{{text-align:left}}
 .off{{color:#b00;font-weight:600}} .kpi{{display:flex;gap:18px;flex-wrap:wrap;margin:12px 0}}
 .kpi div{{background:#f7f7f9;border:1px solid #e6e6ea;border-radius:8px;padding:10px 14px}}
 .kpi b{{display:block;font-size:18px}}
</style>
<h1>스텔스(무등화) 차량 감시 리포트</h1>
<div class="kpi">
 <div><b>{summary['vehicles']}</b>검출 차량</div>
 <div><b>{summary['off']}</b>무등화 판정</div>
 <div><b>{summary['on']}</b>점등</div>
 <div><b>{summary['unknown']}</b>판정불가</div>
 <div><b>{summary['events']}</b>확정 이벤트</div>
 <div><b>{summary['latency_p90_ms']} ms</b>p90 지연</div>
</div>
<p>입력: {summary['input']} · 카메라: {summary['camera']} · 뷰: {summary['view']} ·
검출기: {summary['detector']} · 보조 CNN: {summary['lamp_cnn']} · 생성 {summary['created']}</p>
<h2>확정 이벤트(무등화 지속)</h2>
<table><tr><th>frame</th><th>track</th><th>증거</th><th>box</th></tr>{ev}</table>
<h2>프레임별 판정</h2>
<table><tr><th>frame</th><th>차량</th><th>점등</th><th>무등화</th><th>판정불가</th><th>지연(ms)</th></tr>
{rows}</table>
</html>"""


def main():
    ap = argparse.ArgumentParser(description="스텔스(무등화) 차량 감시 프로그램")
    ap.add_argument("--input", required=True, help="프레임 폴더 / 이미지 / mp4")
    ap.add_argument("--out", default=None)
    ap.add_argument("--detector", default=str(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx"))
    ap.add_argument("--lamp-cnn", default=str(ROOT / "models" / "lamp_cnn_96.onnx"))
    ap.add_argument("--no-cnn", action="store_true", help="보조 CNN 없이 규칙만 사용")
    ap.add_argument("--state-model", default="stack",
                    choices=["rule", "cnn", "contrast", "stack", "auto", "clip", "consensus"],
                    help="등화 상태 모델 (기본 stack: CNN+대비 결합, auto: 어두우면 밝기정규화 CNN)")
    ap.add_argument("--combine", default="rescue", choices=["rule", "cnn", "or", "and", "rescue"],
                    help="규칙·CNN 결합 방식 (기본 or: 하나라도 점등 증거면 ON)")
    ap.add_argument("--view", default="auto", choices=["auto", "rear", "front"])
    ap.add_argument("--min-judge-width", type=int, default=0,
                    help="등화 판정 최소 차량 폭(px). 이보다 작으면 UNKNOWN (0=비활성)")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--fps", type=float, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--camera", default="")
    ap.add_argument("--save-annotated", action="store_true", default=True)
    ap.add_argument("--profile", default="",
                    help="카메라 프로필 JSON 경로(configs/camera_profiles.json)")
    ap.add_argument("--allow-off", action="store_true", default=False,
                    help="OFF(무등화) 단정 허용. 720x480 기본은 금지(오경보 위험)")
    ap.add_argument("--privacy", action="store_true", default=True,
                    help="번호판 마스킹·메타데이터 제거(기본 켜짐)")
    ap.add_argument("--no-privacy", dest="privacy", action="store_false")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
