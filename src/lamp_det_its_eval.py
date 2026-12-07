"""램프 검출기의 실제 ITS 적용 평가 (E62)

질문: 램프를 물체로 검출하면 30px ITS 차량에서도 점등/소등이 갈리는가?
평가: 사람 라벨 196건(labels.csv + HUMAN)에 램프 검출기를 적용해
      ON 재현율(램프가 검출됨) / OFF 특이도(램프가 검출되지 않음)를 계산.
출력: results/lamp_det_its.json
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lamp_features as L
from eval_its_labelset import HUMAN

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RUN = ROOT / "runs_audit" / "20261206_2221"


def main():
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "models" / "lamp_det.pt"))
    rows = list(csv.DictReader((RUN / "labels.csv").open(encoding="utf-8-sig")))
    on_hit = on_n = off_hit = off_n = 0
    conf_rows = []
    for r in rows:
        human = HUMAN.get(int(r["idx"]))
        if human not in ("ON", "OFF"):
            continue
        img = L.read_image(RUN / r["crop"])
        if img is None:
            continue
        res = m.predict(img, imgsz=128, conf=0.25, verbose=False)[0]
        found = len(res.boxes) > 0
        best = float(res.boxes.conf.max()) if found else 0.0
        conf_rows.append({"idx": r["idx"], "human": human, "lamp": int(found), "conf": round(best, 3),
                          "width": r.get("width", "")})
        if human == "ON":
            on_n += 1
            on_hit += int(found)
        else:
            off_n += 1
            off_hit += int(not found)
    out = {"labeled": on_n + off_n, "on_n": on_n, "off_n": off_n,
           "on_lamp_recall": round(on_hit / max(1, on_n), 3),
           "off_no_lamp_rate": round(off_hit / max(1, off_n), 3),
           "balanced": round((on_hit / max(1, on_n) + off_hit / max(1, off_n)) / 2, 3)}
    (ROOT / "results" / "lamp_det_its.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    with (ROOT / "results" / "lamp_det_its_rows.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(conf_rows[0].keys()))
        w.writeheader(); w.writerows(conf_rows)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
