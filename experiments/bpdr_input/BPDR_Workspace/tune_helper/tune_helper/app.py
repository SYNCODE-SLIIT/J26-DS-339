"""Tune Helper, trial version. Finds parts with no clear tune, asks for a hum of only that part, gives accepted.wav through Component 1 (unchanged).
python -m tune_helper.app [--port 8528] [--open]     Runs only on this computer; recordings stay in tune_helper/recordings until deleted on the page."""
from __future__ import annotations
import argparse, io, json, re, shutil, socket, sys, threading, time, uuid, webbrowser
from pathlib import Path
from typing import Any, Dict, Optional
import anyio, numpy as np, soundfile as sf, uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
from . import better as B, find, join as J
from component1 import prepare
from component1.handover import _load, _to_rate, as_is
HERE = Path(__file__).resolve().parent; KEEP = HERE.parent / "recordings"; SR = J.SR; MOST = 25 * 1024 * 1024; LONGEST = 20.; SID = re.compile(r"[0-9a-f]{16}"); LOCK = threading.Lock()
SOUNDS = ("input", "current", "try", "lead", "accepted", "better_0", "better_1", "better_2", "better_3", "voice")

IDEAS_BY = "rules"
class Say(Exception): """a message for the person"""
def folder(q: Request) -> Path:
    s = q.path_params["sid"]; d = KEEP / s
    if not SID.fullmatch(s) or not d.is_dir(): raise Say("That recording is no longer here. Please start again.")
    return d
def state(d: Path, new: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    f = d / "state.json"
    if new is not None: f.write_text(json.dumps(new, indent=1), encoding="utf-8"); return new
    return json.loads(f.read_text(encoding="utf-8"))
def note(s: Dict[str, Any], what: str, **more: Any) -> None: s["log"].append(dict(what=what, at=round(time.time() - s["began"], 1), **more))
def write(p: Path, x: np.ndarray) -> None: sf.write(p, np.clip(x, -1, 1), SR, subtype="PCM_16")
def read(p: Path) -> np.ndarray: return sf.read(p)[0]
def sound_of(raw: bytes, d: Path, name: str) -> np.ndarray:
    if raw[:4] != b"RIFF": raise Say("Please record your voice first.")
    f = d / f"{name}.wav"; f.write_bytes(raw); x, sr = _load(f); x = _to_rate(x[: int(LONGEST * sr)], sr)
    if len(x) < SR or np.abs(x).max() < .003: raise Say("We heard almost nothing. Please try again, a little closer to the microphone.")
    return x
def view(d: Path, s: Dict[str, Any]) -> Dict[str, Any]:
    x = read(d / "current.wav"); n = 160; e = np.array([np.abs(z).max() if len(z) else 0 for z in np.array_split(x, n)]); return dict(id=d.name, seconds=round(len(x) / SR, 2), parts=s["parts"], whole=s["whole"], spoken=bool(s.get("spoken")), shape=(e / max(1e-6, e.max())).round(2).tolist())

def begin(raw: bytes) -> Dict[str, Any]:
    d = KEEP / uuid.uuid4().hex[:16]; d.mkdir(parents=True)
    try:
        x = sound_of(raw, d, "input"); write(d / "current.wav", x); u = find.unclear(x, SR); P = [[float(a), float(b)] for a, b in u["parts"]]; s = dict(began=time.time(), spoken=bool(u["share"] >= .5), parts=P, whole=bool(u["share"] >= .5 or len(P) > 2), changed=False, words_lost=False, log=[]); note(s, "recorded", seconds=len(x) / SR, parts=P, share=float(u["share"])); state(d, s); return view(d, s)
    except BaseException: shutil.rmtree(d, ignore_errors=True); raise
def choose(d: Path, at: float) -> Dict[str, Any]:
    """the person points at a place we did not find"""
    s = state(d); x = read(d / "current.wav"); c = J.pitch(x); a, b = (max(0., find.breath(c, at - 1.5)), min(len(x) / SR, find.breath(c, at + 1.5)))
    if a >= b: raise Say("Please choose a place inside the recording.")
    s["parts"] = [[a, b]]; s["whole"] = False; note(s, "pointed", part=[a, b]); state(d, s); return view(d, s)
def lead(d: Path) -> Dict[str, Any]:
    s = state(d)
    if not s["parts"]: raise Say("There is nothing left to hum.")
    a, b = s["parts"][0]; x = read(d / "current.wav"); z = x[max(0, int((a - J.LEAD) * SR)): int(a * SR)]; ok = len(z) > SR and np.isfinite(J.pitch(z)).sum() >= 60
    if ok: write(d / "lead.wav", z)
    return dict(ok=bool(ok), most=round(min(LONGEST, 1.5 * J.LEAD + 2 * (b - a) + 2), 1))
def hum(d: Path, raw: bytes) -> Dict[str, Any]:
    s = state(d)
    if not s["parts"]: raise Say("There is nothing left to hum.")
    h = sound_of(raw, d, "hum"); r = J.join(read(d / "current.wav"), tuple(s["parts"][0]), h, limit=J.UNSURE); y = r.pop("sound"); ok = y is not None and len(y) / SR <= LONGEST;
    if y is not None and not ok: r["why"] = "too long"
    note(s, "hummed part", ok=ok, seconds=len(h) / SR, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k in ("distance", "shift", "entry", "why", "waited", "sure")})
    if ok: write(d / "try.wav", y); s["new"] = [float(q) for q in r["new_part"]]; state(d, s); return dict(ok=True, new=s["new"], sure=bool(r["sure"]))
    s["misses"] = s.get("misses", 0) + 1; state(d, s); return dict(ok=False, misses=s["misses"])
def step(d: Path, what: str) -> Dict[str, Any]:
    """use: the joined version; fine: the part was fine; keep: leave everything as it is now; first: back to the first recording"""
    s = state(d); note(s, what, part=s["parts"][:1])
    if what == "use":
        if not (d / "try.wav").is_file() or "new" not in s: raise Say("Please hum that part first.")
        a, b = s["parts"].pop(0); more = s.pop("new")[1] - b; s["parts"] = [[q + more, w + more] for q, w in s["parts"]]; (d / "try.wav").replace(d / "current.wav"); s.update(changed=True, words_lost=True)
    elif what == "fine": s["parts"] = [] if s["whole"] else s["parts"][1:]; s["whole"] = False
    elif what == "keep": s.update(parts=[], whole=False)
    elif what == "first": write(d / "current.wav", _to_rate(*_load(d / "input.wav"))[: int(LONGEST * SR)]); s.pop("new", None); s.update(parts=[], whole=False, changed=False, words_lost=False, hummed=False, better="")
    else: raise Say("Something went wrong. Please try again.")
    s["misses"] = 0; state(d, s); return view(d, s)
def whole(d: Path, raw: bytes) -> Dict[str, Any]:
    s = state(d); x = sound_of(raw, d, "whole"); write(d / "current.wav", x); s.update(parts=[], whole=False, changed=True, words_lost=True, hummed=True); note(s, "hummed whole", seconds=len(x) / SR); state(d, s); return view(d, s)
def options(d: Path) -> Dict[str, Any]:
    """versions made from the person's own voice, best first; the plain one is always the last"""
    s = state(d); x = read(d / "current.wav"); L = []; why = ""; t = time.time()
    try:
        if s.get("hummed"): L = [(dict(clear="Your words, extra clear", song="Your words, more like a song")[q["kind"]], q["sound"]) for q in B.words_on_tune(_to_rate(*_load(d / "input.wav"))[: int(LONGEST * SR)], x)]
        elif not s.get("spoken"): L = [("Your singing, made better", B.sing_better(x)["sound"])]
    except B.CanNot as e: why = str(e)
    if not L: note(s, "no better version", why=why); state(d, s); return dict(options=[], why=why)
    L.append(("Only your hum" if s.get("hummed") else "Just as you recorded it", x))
    for i, (_, y) in enumerate(L): write(d / f"better_{i}.wav", y)
    s["names"] = [n for n, _ in L]; note(s, "offered", names=s["names"], took=round(time.time() - t, 1)); state(d, s); return dict(options=s["names"], why="")
def ideas(d: Path) -> Dict[str, Any]:
    """three new tunes for words that were only read, made by simple rules (the trained model in ideas.py is not used until listeners prefer it). Twice at most"""
    s = state(d); k = s.get("ideas", 0); t = time.time()
    if not s.get("spoken"): raise Say("These ideas are only for words that were read.")
    if k >= 2: raise Say("These are all the ideas we have. Please hum the tune, or use your recording as it is.")
    try: L = [(f"Idea {3 * k + i + 1}", v["sound"]) for i, v in enumerate(B.new_tunes(_to_rate(*_load(d / "input.wav"))[: int(LONGEST * SR)], IDEAS_BY, 3, seed=k))]
    except B.CanNot as e: raise Say(str(e))
    L.append(("Just as you recorded it", _to_rate(*_load(d / "input.wav"))[: int(LONGEST * SR)])); s.update(ideas=k + 1, names=[n for n, _ in L], hummed=False, parts=[], whole=False)
    for i, (_, y) in enumerate(L): write(d / f"better_{i}.wav", y)
    note(s, "ideas", by=IDEAS_BY, names=s["names"], took=round(time.time() - t, 1)); state(d, s); return dict(options=s["names"], more=k == 0)
def pick(d: Path, n: int) -> Dict[str, Any]:
    s = state(d)
    if not 0 <= n < len(s.get("names", [])): raise Say("Please pick one of the versions.")
    note(s, "picked", name=s["names"][n]); sung = s.get("hummed") and n < len(s["names"]) - 1; (d / "voice.wav").unlink(missing_ok=True)
    # words sung on a hum lose the hummed rhythm (tools/true_tune_check.py: 12 to 28 points), so they are for listening and the hum itself is handed on
    write(d / ("voice.wav" if sung else "current.wav"), read(d / f"better_{n}.wav"))
    if s.get("hummed"): s["better"] = ""
    if n < len(s["names"]) - 1: s.update(changed=True, words_lost=False if s.get("hummed") else s["words_lost"], better=s["names"][n])
    state(d, s); return view(d, s)
def finish(d: Path) -> Dict[str, Any]:
    s = state(d); voice = bool(s.get("hummed") and s.get("better") and (d / "voice.wav").is_file()); r = prepare(d / "current.wav", d); ok = bool(r["accepted_audio"])
    if not ok: as_is(d / "current.wav", d)                     # a trial page never sends anybody away
    out = dict(accepted_audio=str(d / "accepted.wav"), prepared_by_component1=ok, pitch_changed=s["changed"], timing_changed=s["changed"], words_lost=s["words_lost"] or voice, separate_voice=voice, component1=r["handoff_status"]); (d / "tune_helper_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); note(s, "finished", **{k: v for k, v in out.items() if k != "accepted_audio"}); state(d, s); return dict(ok=True, changed=s["changed"], better=s.get("better", ""), voice=voice, warnings=r["warnings"] if ok else [])

async def body(q: Request) -> bytes:
    raw = bytearray()
    async for p in q.stream():
        raw += p
        if len(raw) > MOST: raise Say("This file is too big. Please use one under 25 MB.")
    return bytes(raw)
async def run(f: Any, *a: Any) -> JSONResponse:
    def go() -> Any:
        with LOCK: return f(*a)
    return JSONResponse(await anyio.to_thread.run_sync(go))
def safe(f: Any) -> Any:
    async def g(q: Request) -> Any:
        try: return await f(q)
        except Say as e: return JSONResponse({"error": str(e)}, status_code=400)
        except Exception as e: print(f"failed: {e!r}", file=sys.stderr); return JSONResponse({"error": "Something went wrong. Please try again."}, status_code=500)
    return g
async def page(_: Request) -> FileResponse: return FileResponse(HERE / "page.html", headers={"Cache-Control": "no-store"})
async def r_begin(q: Request) -> Any: return await run(begin, await body(q))
async def r_do(q: Request) -> Any:
    d, w = folder(q), q.path_params["what"]
    if w == "hum": return await run(hum, d, await body(q))
    if w == "whole": return await run(whole, d, await body(q))
    if w == "choose": return await run(choose, d, float(json.loads(await body(q))["at"]))
    if w == "options": return await run(options, d)
    if w == "ideas": return await run(ideas, d)
    if w == "pick": return await run(pick, d, int(json.loads(await body(q))["n"]))
    if w == "lead": return await run(lead, d)
    if w == "finish": return await run(finish, d)
    return await run(step, d, w)
async def r_sound(q: Request) -> Any:
    n = q.path_params["name"]; f = folder(q) / f"{n}.wav"
    if n not in SOUNDS or not f.is_file(): return JSONResponse({"error": "That recording is no longer here."}, status_code=404)
    return FileResponse(f, media_type="audio/wav", headers={"Cache-Control": "no-store"})
async def r_forget(q: Request) -> JSONResponse: shutil.rmtree(folder(q)); return JSONResponse({"ok": True})
app = Starlette(routes=[Route("/", page), Route("/api/record", safe(r_begin), methods=["POST"]), Route("/api/{sid}/{name}.wav", safe(r_sound)), Route("/api/{sid}/{what}", safe(r_do), methods=["POST"]), Route("/api/{sid}", safe(r_forget), methods=["DELETE"])], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])])
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--port", type=int, default=8528); a.add_argument("--open", action="store_true"); o = a.parse_args()
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", o.port)) == 0: sys.exit(f"Port {o.port} is already in use. Try another one with --port.")
    if o.open: threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{o.port}"]).start()
    print(f"Open http://127.0.0.1:{o.port}", flush=True); uvicorn.run(app, host="127.0.0.1", port=o.port, log_level="warning")
