"""합성 '램프만 소등' 학습쌍 (E32)

문제: 통제쌍(램프만 바꾼 20쌍)에서 어떤 외관 모델(CNN 0.60, CLIP 0.50)도 무너진다.
      학습 데이터에 '램프만 다른 쌍'이 없기 때문이다.
해법: 실제 ON 크롭에서 램프 영역만 감광해 OFF를 합성하고, 그 쌍을 학습에 추가한다.
      통제쌍 20쌍은 평가에만 쓴다(오염 금지).

합성 절차
  1) 램프 마스크 = 붉은 등화(R−max(G,B)>20 & R>70) ∪ 흰 점광(V>200 & S<70)
  2) 마스크 팽창 후, 주변 배경(중앙값 블러)으로 대체하되 밝기를 0.35배로 감쇠
  3) 변경이 국소적인지(diff bbox 면적 비율)와 등화 증거가 실제로 줄었는지 확인

출력: D:\\Cache\\stealth_w4\\synth_off\\*.jpg, results/synth_off_stats.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lamp_features as L
from final_pair_eval_io import load_pairs

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
OUT = Path(r"D:\Cache\stealth_w4\synth_off")
OUT.mkdir(parents=True, exist_ok=True)


def make_off(crop, gain=0.80, feather=9):
    """램프 영역만 '부드럽게 감광'해 소등 버전을 만든다(하드 대체 금지).

    - 마스크는 램프처럼 밝고 작은 연결요소만 채택(면적 0.5~6%, 채움률 0.35 이상)
    - 마스크를 가우시안으로 흐려 경계를 부드럽게 하고, 곱셈으로 밝기만 낮춘다
    - 큰 밝은 영역(노면 표시·표지)은 제외해 아티팩트를 막는다
    """
    if crop is None or crop.size == 0:
        return None, {}
    h, w = crop.shape[:2]
    area = float(h * w)
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    red = ((r - np.maximum(g, b)) > 20) & (r > 70)
    white = (v > 200) & (s < 70)

    keep = np.zeros((h, w), np.uint8)
    for mask in (red, white):
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8) * 255, 8)
        for k in range(1, n):
            a_px = int(st[k, cv2.CC_STAT_AREA])
            bw = max(1, int(st[k, cv2.CC_STAT_WIDTH])); bh = max(1, int(st[k, cv2.CC_STAT_HEIGHT]))
            fill = a_px / float(bw * bh)
            if a_px < 6 or a_px > 0.06 * area:      # 너무 작거나 큰 덩어리 제외
                continue
            if fill < 0.35:                          # 점광처럼 채워진 형태만
                continue
            if bh > 0.45 * h:                        # 세로로 긴 영역 제외
                continue
            keep[lab == k] = 1
    if keep.sum() == 0:
        return None, {"lamps_px": 0}

    soft = cv2.GaussianBlur(keep.astype(np.float32), (feather * 2 + 1, feather * 2 + 1), 0)
    soft = np.clip(soft, 0, 1)[:, :, None]
    out = (crop.astype(np.float32) * (1.0 - gain * soft)).astype(np.uint8)
    # 색 포화도도 함께 낮춰 '꺼진' 느낌을 준다(램프 영역만)
    hsv2 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv2[:, :, 1] = hsv2[:, :, 1] * (1.0 - 0.35 * soft[:, :, 0])
    out = cv2.cvtColor(np.clip(hsv2, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    diff = np.abs(out.astype(np.int16) - crop.astype(np.int16)).max(axis=2) > 8
    ratio = float(diff.mean())
    f_on, f_off = L.lamp_features(crop), L.lamp_features(out)
    if ratio > 0.12:                 # 변경이 너무 넓으면 학습 표본으로 쓰지 않는다
        return None, {"reject": "too_broad", "ratio": round(ratio, 4)}
    return out, {"lamps_px": int((keep > 0).sum()), "diff_area_ratio": round(ratio, 4),
                 "red_on": round(f_on["lower_red_ratio"], 4) if f_on else None,
                 "red_off": round(f_off["lower_red_ratio"], 4) if f_off else None,
                 "white_on": round(f_on["white_hot_ratio"], 4) if f_on else None,
                 "white_off": round(f_off["white_hot_ratio"], 4) if f_off else None}


def main():
    items = [i for i in load_pairs() if i["split"] == "train"]
    stats = []
    made = 0
    for it in items:
        on_img = L.read_image(it["on"])
        if on_img is None:
            continue
        off_img, st = make_off(on_img)
        if off_img is None:
            continue
        fp = OUT / f"{it['key']}_synthoff.jpg"
        cv2.imencode(".jpg", off_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(fp))
        st["key"] = it["key"]; st["path"] = str(fp)
        stats.append(st)
        made += 1
    good = [s for s in stats if s.get("red_off") is not None and
            (s["red_off"] < s["red_on"] or s["white_off"] < s["white_on"])]
    summary = {"train_pairs": len(items), "synth_made": made, "effective": len(good),
               "lambda_red_drop_mean": round(float(np.mean([s["red_on"] - s["red_off"] for s in good])), 4) if good else 0,
               "diff_area_mean": round(float(np.mean([s["diff_area_ratio"] for s in stats])), 4) if stats else 0}
    (ROOT / "results" / "synth_off_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "results" / "synth_off_detail.json").write_text(
        json.dumps(stats[:50], ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
