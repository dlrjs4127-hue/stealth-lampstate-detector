"""시간축 확정 (E64) — track_id 기반

앱이 이미 IoU 트래커로 track_id를 부여한다. 트랙 단위로 상태를 모아
'프레임 깜빡임'과 '트랙 확정'을 계산한다.

출력: results/track_confirm_<run>.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\Desktop\Aside\독립심화\stealth-lampstate-detector")
RES = ROOT / "results"


def main(run_dir):
    run_dir = Path(run_dir)
    rows = [json.loads(l) for l in (run_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    tracks = defaultdict(lambda: {"states": []})
    for r in rows:
        tracks[r.get("track_id")]["states"].append(str(r.get("state", "unknown")))

    multi = {k: v for k, v in tracks.items() if len(v["states"]) >= 2}
    on_tracks = [v for v in multi.values() if v["states"].count("on") * 2 > len(v["states"])]
    no_on = [v for v in multi.values() if v["states"].count("on") == 0]
    unknown_only = [v for v in multi.values() if all(s == "unknown" for s in v["states"])]
    flip = [v for v in multi.values() if len(set(v["states"])) > 1]

    out = {"run": run_dir.name,
           "frames": len({int(r.get("frame_index", 0)) for r in rows}),
           "detections": len(rows), "tracks": len(tracks), "tracks_multi": len(multi),
           "on_tracks": len(on_tracks), "no_on_tracks": len(no_on),
           "unknown_only_tracks": len(unknown_only),
           "flip_tracks": len(flip),
           "flip_rate": round(len(flip) / max(1, len(multi)), 3),
           "mean_track_len": round(sum(len(v["states"]) for v in multi.values()) / max(1, len(multi)), 2),
           "confirmed_off_tracks": sum(1 for v in multi.values()
                                       if v["states"].count("off") >= 2)}
    (RES / f"track_confirm_{run_dir.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"D:\Cache\run_track_consensus")
