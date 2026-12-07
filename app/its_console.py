"""ITS 관제 콘솔 — 카메라를 골라 바로 분석·판정하는 로컬 웹 프로그램

실행
    D:\\Cache\\stealth_env\\Scripts\\python.exe app\\its_console.py
    → 브라우저에서 http://127.0.0.1:8770 접속

기능
 1) ITS Open API 카메라 목록(실시간 스트림 URL) + 로컬 수집 세트를 함께 보여준다
 2) 카메라를 고르면 ① 적합성 등급(관측 가능성) ② 등화 판정 실행 ③ 주석 프레임·리포트를 만든다
 3) 결과는 runs_console/<카메라>/ 에 저장되고 report.html 로 열린다

설계 메모
 - 인터넷이 막힌 환경(샌드박스)에서는 실시간 스트림 대신 로컬 수집 프레임을 사용한다.
 - 분석은 백그라운드 스레드에서 돌고, 화면은 /api/job/<id> 를 폴링한다.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from observability import analyze, analyze_cameras, grade_advice  # noqa: E402

ITS_NIGHT = Path(r"D:\Cache\its_night")
CLIP_CACHE = Path(r"D:\Cache\its_video")
OUT_ROOT = ROOT / "runs_console"
SECRETS = Path(r"D:\Desktop\Aside\stealth_vehicle_ai\config\secrets.local.json")
API = "https://openapi.its.go.kr:9443/cctvInfo"
PORT = 8770

JOBS = {}
JOB_LOCK = threading.Lock()


# ------------------------------------------------------------------ ITS API
def api_key():
    try:
        return str(json.loads(SECRETS.read_text(encoding="utf-8")).get("its_api_key", "")).strip()
    except Exception:
        return ""


def its_cameras(timeout=8):
    key = api_key()
    if not key:
        return [], "ITS API 키 없음"
    bbox = "minX=126.85&maxX=127.20&minY=37.35&maxY=37.62"
    url = f"{API}?apiKey={urllib.parse.quote(key)}&type=json&cctvType=2&getType=json&{bbox}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        cams = data.get("response", {}).get("data", [])
        return [{"name": c["cctvname"], "url": c.get("cctvurl", ""), "kind": "live"} for c in cams], ""
    except Exception as e:
        return [], f"ITS API 접속 실패: {type(e).__name__}"


def local_sets():
    out = []
    if ITS_NIGHT.exists():
        for d in sorted(ITS_NIGHT.iterdir(), reverse=True):
            if d.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}_\d{4}", d.name):
                out.append({"name": d.name, "url": str(d), "kind": "local_set"})
    return out


def local_clips():
    out = []
    if CLIP_CACHE.exists():
        for f in sorted(CLIP_CACHE.glob("*.mp4")):
            out.append({"name": f.stem, "url": str(f), "kind": "local_clip"})
    return out


# ------------------------------------------------------------------ 실행
def _extract_frames(mp4: Path, dst: Path, fps=3):
    dst.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    if ff:
        subprocess.run([ff, "-y", "-v", "error", "-i", str(mp4), "-vf", f"fps={fps}",
                        str(dst / "f_%03d.png")], check=False, capture_output=True)
    if not any(dst.glob("*.png")):
        import cv2
        cap = cv2.VideoCapture(str(mp4)); i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % max(1, int(30 / fps)) == 0:
                cv2.imencode(".png", fr)[1].tofile(str(dst / f"f_{i:05d}.png"))
            i += 1
        cap.release()
    return sorted(dst.glob("*.png"))


def _fetch_stream(url: str, seconds=20, max_bytes=14 * 1024 * 1024) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.time(); chunks = []; total = 0
    with urllib.request.urlopen(req, timeout=15) as r:
        while time.time() - t0 < seconds and total < max_bytes:
            b = r.read(262144)
            if not b:
                break
            chunks.append(b); total += len(b)
    return b"".join(chunks)


def _safe(name):
    return re.sub(r"[^0-9A-Za-z가-힣_.-]+", "_", name)[:60]


def run_job(job_id, camera, source, kind, opts):
    from stealth_lamp_watch import OnnxDetector, run as pipeline_run
    det = OnnxDetector(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx", imgsz=960, conf=0.30)
    work = OUT_ROOT / _safe(camera)
    work.mkdir(parents=True, exist_ok=True)
    try:
        with JOB_LOCK:
            JOBS[job_id]["stage"] = "소스 준비"
        if kind == "live":
            mp4 = CLIP_CACHE / f"{_safe(camera)}.mp4"
            CLIP_CACHE.mkdir(parents=True, exist_ok=True)
            data = _fetch_stream(source, seconds=int(opts.get("seconds", 20)))
            mp4.write_bytes(data)
            frames = _extract_frames(mp4, work / "frames")
        elif kind == "local_clip":
            frames = _extract_frames(Path(source), work / "frames")
        else:
            frames = sorted([p for p in Path(source).rglob("*")
                             if p.suffix.lower() in (".png", ".jpg")])
        if not frames:
            raise RuntimeError("프레임을 얻지 못했습니다(스트림 또는 경로 확인)")

        with JOB_LOCK:
            JOBS[job_id]["stage"] = "적합성 진단"
        obs = analyze(frames, det, min_width=int(opts.get("gate", 60)))
        obs["advice"] = grade_advice(obs["grade"])

        with JOB_LOCK:
            JOBS[job_id]["stage"] = "등화 판정 실행"
        from argparse import Namespace
        args = Namespace(input=str(work / "frames") if kind != "local_set" else source,
                         out=str(work / "run"), detector=str(ROOT / "models" / "vehicle_coco_yolov8n_960.onnx"),
                         lamp_cnn=str(ROOT / "models" / "lamp_cnn_96.onnx"),
                         no_cnn=False, combine="rescue", view="rear",
                         state_model=opts.get("state_model", "stack"),
                         min_judge_width=int(opts.get("gate", 60)),
                         privacy=True,
                         profile=str(ROOT / "configs" / "camera_profiles.json"),
                         conf=0.30, imgsz=960, fps=0, stride=1, camera=camera,
                         save_annotated=True)
        summary = pipeline_run(args)

        ann = sorted((work / "run" / "annotated").glob("*.jpg"))[:3]
        result = {"camera": camera, "kind": kind, "observability": obs, "summary": summary,
                  "annotated": [f"/files/{_safe(camera)}/run/annotated/{p.name}" for p in ann],
                  "report": f"/files/{_safe(camera)}/run/report.html",
                  "review": f"/files/{_safe(camera)}/run/review.html",
                  "summary_md": f"/files/{_safe(camera)}/run/summary.md",
                  "finished": time.strftime("%H:%M:%S")}
        with JOB_LOCK:
            JOBS[job_id].update({"status": "done", "stage": "완료", "result": result})
    except Exception as e:
        with JOB_LOCK:
            JOBS[job_id].update({"status": "error", "stage": "실패",
                                 "error": f"{type(e).__name__}: {e}",
                                 "trace": traceback.format_exc()[-1500:]})


# ------------------------------------------------------------------ HTTP
PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<title>ITS 등화 판정 콘솔</title>
<style>
:root{--bg:#0f1216;--card:#171c22;--line:#28313b;--tx:#e6edf3;--mut:#8b98a5;--ok:#4ade80;--warn:#fbbf24;--bad:#f87171}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.6 -apple-system,'Malgun Gothic',sans-serif}
header{padding:18px 22px;border-bottom:1px solid var(--line);display:flex;align-items:baseline;gap:14px}
header h1{font-size:17px;margin:0;font-weight:650}
header span{color:var(--mut);font-size:12px}
main{display:grid;grid-template-columns:340px 1fr;gap:0;height:calc(100vh - 60px)}
aside{border-right:1px solid var(--line);overflow:auto;padding:14px}
aside h2{font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.08em;margin:14px 0 6px}
.cam{padding:8px 10px;border:1px solid var(--line);border-radius:8px;margin-bottom:6px;cursor:pointer;background:var(--card)}
.cam:hover{border-color:#3d4b5a}
.cam.sel{border-color:var(--ok);box-shadow:0 0 0 1px var(--ok) inset}
.cam b{display:block;font-size:13px;font-weight:600}
.cam i{color:var(--mut);font-size:11px;font-style:normal}
section{padding:18px 22px;overflow:auto}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:14px}
button{background:#1f6feb;border:0;color:#fff;padding:9px 16px;border-radius:8px;font-size:13px;cursor:pointer}
button.ghost{background:transparent;border:1px solid var(--line);color:var(--tx)}
select,input{background:var(--card);border:1px solid var(--line);color:var(--tx);padding:8px;border-radius:8px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card b{display:block;font-size:20px;font-weight:650}
.card i{color:var(--mut);font-size:11px;font-style:normal}
.grade{font-size:34px;font-weight:700}
.A{color:var(--ok)} .B{color:var(--warn)} .C{color:var(--bad)}
table{border-collapse:collapse;font-size:12.5px;width:100%}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right}
th{color:var(--mut);font-weight:500} td:first-child,th:first-child{text-align:left}
.imgs{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px}
.imgs img{width:100%;border:1px solid var(--line);border-radius:6px}
.mut{color:var(--mut)} .err{color:var(--bad);white-space:pre-wrap;font-size:12px}
</style>
<header><h1><a href="/api/cards" target="_blank" style="float:right;font-size:12px;padding:6px 10px;border:1px solid #cfd6dd;border-radius:8px;text-decoration:none;color:#16202b;margin:8px 12px 0 0">카메라 성적표</a>ITS 등화 판정 콘솔</h1><span id="hint">카메라를 고르고 분석을 실행하세요</span></header>
<div style="padding:8px 22px;background:#1b2129;border-bottom:1px solid #28313b;color:#8b98a5;font-size:11.5px">연구·검토용 참고자료이며 <b style="color:#e6edf3">법적 효력이 없습니다</b>. 번호판 마스킹 기본 적용 · 보관 검토 30일 / 주석 7일 / 로그 90일 / 클립 7일 · 확정 판정도 사람 검토를 대체하지 않습니다.</div>
<main>
<aside>
  <h2>ITS 실시간 카메라</h2><div id="live"></div>
  <h2>로컬 수집 세트</h2><div id="local"></div>
  <h2>저장된 클립</h2><div id="clips"></div>
</aside>
<section>
  <div class="row">
    <b id="selname">선택 없음</b>
    <select id="model">
      <option value="stack">stack (CNN+대비)</option>
      <option value="contrast">contrast (밝기 불변)</option>
      <option value="cnn">cnn</option>
      <option value="rule">rule (규칙)</option>
    </select>
    <select id="gate">
      <option value="60">게이트 60px(권장)</option>
      <option value="40">게이트 40px</option>
      <option value="0">게이트 없음</option>
    </select>
    <button id="run" disabled>분석 실행</button>
    <span class="mut" id="status"></span>
  </div>
  <div id="result"></div>
</section>
</main>
<script>
let sel=null, cams={live:[],local:[],clips:[]};
async function load(){
  const r=await fetch('/api/cameras'); const d=await r.json();
  cams=d;
  const mk=(arr,kind)=>arr.map(c=>`<div class="cam" data-kind="${kind}" data-name="${encodeURIComponent(c.name)}" data-url="${encodeURIComponent(c.url)}">
    <b>${c.name}</b><i>${kind==='live'?'실시간 스트림':(kind==='local_clip'?'mp4':'수집 프레임')}</i></div>`).join('');
  document.getElementById('live').innerHTML=mk(d.live,'live')||'<span class="mut">없음</span>';
  document.getElementById('local').innerHTML=mk(d.local,'local_set');
  document.getElementById('clips').innerHTML=mk(d.clips,'local_clip');
  if(d.api_error) document.getElementById('hint').textContent=d.api_error+' (로컬 데이터로 실행 가능)';
  document.querySelectorAll('.cam').forEach(el=>el.onclick=()=>{
    document.querySelectorAll('.cam').forEach(x=>x.classList.remove('sel'));
    el.classList.add('sel');
    sel={kind:el.dataset.kind,name:decodeURIComponent(el.dataset.name),url:decodeURIComponent(el.dataset.url)};
    document.getElementById('selname').textContent=sel.name;
    document.getElementById('run').disabled=false;
  });
}
document.getElementById('run').onclick=async()=>{
  if(!sel) return;
  document.getElementById('run').disabled=true;
  document.getElementById('result').innerHTML='';
  const body={camera:sel.name,source:sel.url,kind:sel.kind,
    state_model:document.getElementById('model').value,gate:document.getElementById('gate').value};
  const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const {job}=await r.json();
  const tick=async()=>{
    const j=await (await fetch('/api/job/'+job)).json();
    document.getElementById('status').textContent=j.stage||'';
    if(j.status==='done'){ render(j.result); document.getElementById('run').disabled=false; }
    else if(j.status==='error'){ document.getElementById('result').innerHTML='<div class="err">'+j.error+'\\n'+(j.trace||'')+'</div>'; document.getElementById('run').disabled=false; }
    else setTimeout(tick,700);
  }; tick();
};
function render(R){
  const o=R.observability, s=R.summary;
  document.getElementById('result').innerHTML=`
   <div class="cards">
     <div class="card"><i>적합성 등급</i><span class="grade ${o.grade}">${o.grade}</span></div>
     <div class="card"><i>판정 가능 비율(≥60px)</i><b>${(o.judgeable_ratio*100).toFixed(1)}%</b></div>
     <div class="card"><i>차량 폭 중앙값</i><b>${o.width_p50}px</b></div>
     <div class="card"><i>검출 사례</i><b>${s.vehicles}</b></div>
     <div class="card"><i>ON / OFF / UNKNOWN</i><b>${s.on} / ${s.off} / ${s.unknown}</b></div>
     <div class="card"><i>확정 이벤트</i><b>${s.events}</b></div>
   </div>
   <p class="mut">${o.advice}</p>
   <table>
     <tr><th>항목</th><th>값</th></tr>
     <tr><td>프레임 / 초당 차량</td><td>${o.frames} / ${o.vehicles_per_frame}</td></tr>
     <tr><td>차량 폭 p90</td><td>${o.width_p90}px</td></tr>
     <tr><td>과노출 / 흐림 프레임</td><td>${(o.overexposed_ratio*100).toFixed(1)}% / ${(o.blur_ratio*100).toFixed(1)}%</td></tr>
     <tr><td>후면 증거 우세 비율</td><td>${(o.rear_evidence_ratio*100).toFixed(1)}%</td></tr>
     <tr><td>p90 지연</td><td>${s.latency_p90_ms}ms</td></tr>
   </table>
   <div class="imgs">${R.annotated.map(u=>`<img src="${u}">`).join('')}</div>
   <p><a href="${R.report}" target="_blank" style="color:#7cc4ff">상세 리포트</a> · <a href="${R.review}" target="_blank" style="color:#fbbf24">검토 큐 열기</a></p><p class="mut">확정 OFF ${s.policy?.actions?.CONFIRM_OFF ?? 0}건 · 확정 ON ${s.policy?.actions?.CONFIRM_ON ?? 0}건 · 검토 대기 ${s.review_pending ?? 0}건 · 보류 ${s.hold ?? 0}건</p>`;
}
load();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if path == "/api/cameras":
            live, err = its_cameras()
            return self._send(200, {"live": live, "local": local_sets(), "clips": local_clips(),
                                    "api_error": err})
        if path.startswith("/api/job/"):
            jid = path.rsplit("/", 1)[-1]
            with JOB_LOCK:
                j = JOBS.get(jid)
            return self._send(200, j or {"status": "error", "error": "unknown job"})
        if path == "/api/cards":
            sys.path.insert(0, str(ROOT / "src"))
            import camera_card
            cards = camera_card.all_cards()
            for c in cards:
                camera_card.save(c)
            return self._send(200, {"cards": [
                {"camera": c["camera"], "grade": c["grade"],
                 "judgeable_rate": c["judgeable_rate"], "vehicles": c["vehicles"],
                 "html": "/cards/" + "".join(ch if ch.isalnum() else "_" for ch in c["camera"])[:60] + ".html"}
                for c in cards]})
        if path.startswith("/api/card/"):
            cam = urllib.parse.unquote(path[len("/api/card/"):])
            sys.path.insert(0, str(ROOT / "src"))
            import camera_card
            stats = camera_card.collect()
            if cam not in stats:
                return self._send(404, {"error": "no data", "camera": cam,
                                        "known": sorted(stats.keys())[:20]})
            card = camera_card.build_card(cam, stats[cam])
            out = camera_card.save(card)
            return self._send(200, {"card": card, "html": "/cards/" + out.name})
        if path.startswith("/cards/"):
            name = urllib.parse.unquote(path[len("/cards/"):])
            fp = (ROOT / "results" / "cards" / name).resolve()
            if not str(fp).startswith(str((ROOT / "results" / "cards").resolve())) or not fp.exists():
                return self._send(404, {"error": "not found"})
            return self._send(200, fp.read_bytes(), "text/html; charset=utf-8")
        if path.startswith("/files/"):
            rel = urllib.parse.unquote(path[len("/files/"):])
            fp = (OUT_ROOT / rel).resolve()
            if not str(fp).startswith(str(OUT_ROOT.resolve())) or not fp.exists():
                return self._send(404, {"error": "not found"})
            ctype = {"html": "text/html; charset=utf-8", "jpg": "image/jpeg",
                     "png": "image/png", "json": "application/json"}.get(fp.suffix.lstrip("."),
                                                                        "application/octet-stream")
            return self._send(200, fp.read_bytes(), ctype)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/review":
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            fb = ROOT / "runs_console" / "review_feedback.jsonl"
            fb.parent.mkdir(parents=True, exist_ok=True)
            rec = dict(req, at=time.strftime("%Y-%m-%d %H:%M:%S"))
            with fb.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return self._send(200, {"ok": True, "saved": str(fb)})
        if path == "/api/run":
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            jid = f"job{len(JOBS)+1}_{int(time.time())}"
            with JOB_LOCK:
                JOBS[jid] = {"status": "running", "stage": "대기"}
            threading.Thread(target=run_job, args=(jid, req.get("camera", "camera"),
                                                   req.get("source", ""), req.get("kind", "local_set"),
                                                   req), daemon=True).start()
            return self._send(200, {"job": jid})
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"ITS 콘솔 실행 중: http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
