"""실제 ITS 라벨셋 평가 (E44)

사람(Aside)이 81건을 직접 라벨링한 결과로 모델/정책의 실제 성능을 계산한다.
  - ON/OFF/UNK 3분류 정확도
  - 크기 구간별(≥60px, 45~60, <45) 정확도·보류 적합성
  - '보류가 옳았는지'(사람도 UNK인 경우) 비율
출력: results/its_label_eval.json
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
AUD = ROOT / "runs_audit" / "20261206_2221"

HUMAN = {
    1: "ON", 2: "ON", 3: "ON", 4: "ON", 5: "ON", 6: "ON", 7: "ON", 8: "ON", 9: "OFF", 10: "ON",
    11: "ON", 12: "UNK", 13: "ON", 14: "ON", 15: "ON", 16: "ON", 17: "UNK", 18: "UNK", 19: "UNK",
    20: "UNK", 21: "UNK", 22: "UNK", 23: "UNK", 24: "UNK",
    25: "ON", 26: "ON", 27: "ON", 28: "ON", 29: "ON", 30: "ON", 31: "ON", 32: "ON", 33: "ON",
    34: "ON", 35: "ON", 36: "ON", 37: "ON", 38: "ON", 39: "UNK", 40: "UNK", 41: "UNK", 42: "UNK",
    43: "UNK", 44: "UNK", 45: "UNK", 46: "ON", 47: "ON", 48: "UNK",
    49: "ON", 50: "ON", 51: "ON", 52: "ON", 53: "ON", 54: "ON", 55: "ON", 56: "ON", 57: "ON",
    58: "ON", 59: "ON", 60: "ON", 61: "ON", 62: "UNK", 63: "UNK", 64: "UNK", 65: "UNK", 66: "UNK",
    67: "UNK", 68: "UNK", 69: "UNK", 70: "OFF", 71: "ON", 72: "ON",
    73: "ON", 74: "UNK", 75: "UNK", 76: "UNK", 77: "UNK", 78: "UNK", 79: "UNK", 80: "UNK", 81: "ON",
}


def bucket(w):
    return "big" if w >= 60 else ("mid" if w >= 45 else "small")


def main():
    rows = list(csv.DictReader(open(AUD / "labels.csv", encoding="utf-8-sig")))
    ev = []
    for r in rows:
        i = int(r["idx"])
        h = HUMAN.get(i)
        if h is None:
            continue
        s = r["model_state"].upper()
        s = {"ON": "ON", "OFF": "OFF", "UNKNOWN": "UNK"}.get(s, "UNK")
        ev.append({"idx": i, "w": int(r["width"]), "bucket": bucket(int(r["width"])),
                   "human": h, "model": s, "p_stack": float(r["p_stack"]),
                   "rule": r["rule"], "camera": r["camera"]})

    def stats(subset):
        n = len(subset)
        if not n:
            return {}
        agree = sum(1 for e in subset if e["human"] == e["model"])
        dec = [e for e in subset if e["model"] != "UNK"]
        dec_ok = sum(1 for e in dec if e["human"] == e["model"])
        abst = [e for e in subset if e["model"] == "UNK"]
        abst_ok = sum(1 for e in abst if e["human"] == "UNK")
        # 사람이 판정 가능한데 모델이 보류한 경우(과잉 보류)
        over = sum(1 for e in subset if e["model"] == "UNK" and e["human"] in ("ON", "OFF"))
        # 사람이 UNK인데 모델이 확정한 경우(위험한 확정)
        risky = sum(1 for e in subset if e["human"] == "UNK" and e["model"] in ("ON", "OFF"))
        return {"n": n, "agree": agree, "agree_rate": round(agree / n, 4),
                "decisive_n": len(dec), "decisive_acc": round(dec_ok / max(1, len(dec)), 4),
                "abstain_n": len(abst), "abstain_correct": round(abst_ok / max(1, len(abst)), 4) if abst else None,
                "over_abstain": over, "risky_confirm": risky}

    out = {"total": stats(ev),
           "by_bucket": {b: stats([e for e in ev if e["bucket"] == b]) for b in ("big", "mid", "small")},
           "human_dist": dict(Counter(e["human"] for e in ev)),
           "model_dist": dict(Counter(e["model"] for e in ev)),
           "confusion": {f"{h}->{m}": v for (h, m), v in
                         Counter((e["human"], e["model"]) for e in ev).items()}}
    (ROOT / "results" / "its_label_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
