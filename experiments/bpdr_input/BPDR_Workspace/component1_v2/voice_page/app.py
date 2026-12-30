"""Component 1 2.3 as one page: sing, hum or read; hum a part again where no clear tune was heard; pick what sounds best.
The pick changes only voice.wav (for people). accepted.wav (for the next part) is always component1.prepare on the tune itself.
python -m voice_page.app [--port 8530] [--open]     Runs only on this computer; recordings stay in recordings until deleted on the page."""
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
from . import better as B, find, join as J, natural, takes
from component1 import prepare
from component1.clean import clean
from component1.handover import VERSION, _load, _to_rate, listen, next_reader
if not VERSION.startswith("component1-2."): raise ImportError(f"this page needs Component 1 2.x, but found {VERSION}")
HERE = Path(__file__).resolve().parent; KEEP = HERE.parent / "recordings"; SR = J.SR; MOST = 25 * 1024 * 1024; LONGEST = 20.; SID = re.compile(r"[0-9a-f]{16}"); LOCK = threading.Lock()
SOUNDS = ("input", "current", "try", "lead", "accepted", "better_0", "better_1", "better_2", "better_3", "voice", "first", "heard_raw", "heard_sent")
LOST = "We could not find a clear tune in it. Please hum the tune, so that the next step has something to work with."

IDEAS_BY = "rules"
ASK = 2                                  # so many questions about one recording at most; after that we work with what we have
BROKEN = "Something went wrong on our side while checking the notes. Nothing was sent to the next step. Please try again."
CLEAR = 8.                               # dB. None of 99 good recordings (48 read, 51 hummed) is below it. A fan, a motor or a far voice is: it would be sung as a shaky tone
def clearness(x: np.ndarray) -> float:
    """how far the voice stands above noise (Praat's harmonics-to-noise ratio), the middle of all moments with a pitch"""
    import parselmouth as pm
    from parselmouth.praat import call
    h = call(pm.Sound(x / max(1e-9, float(np.abs(x).max())), SR), "To Harmonicity (cc)", .01, 75, .1, 1.).values[0]; h = h[h > -100]; return float(np.median(h)) if len(h) > 30 else 0.
def check_sound(s: Dict[str, Any], x: np.ndarray) -> None: q = clearness(x); s["poor"] = q < CLEAR; note(s, "clearness", db=round(q, 1), poor=s["poor"])
TUNE = .61                               # the note chooser is less certain than this: probably no tune. 0 of 51 hums and 3 of 51 untrained singers are below it, but only 22 of 44 readers: a question, not a detector
UNSURE = "We are not sure about this tune. Please listen to it before you go on."
def no_tune(s: Dict[str, Any], x: np.ndarray) -> None:
    """too vague to be a tune: ask for a hum of the whole tune. When we already know which part is only spoken, that part is asked for instead (3 of 24 half-spoken recordings lost that question before)"""
    if s.get("parts") and not s.get("whole"): s["vague"] = False; return
    try: h = listen(x * min(1., .98 / max(1e-9, float(np.abs(x).max()))), "meant"); c = h.get("certain"); s["vague"] = bool(len(h["notes"]) < 3 or (c is not None and c < TUNE))
    except Exception: c = None; s["vague"] = False
    if s["vague"]: s.update(whole=True, parts=[])
    note(s, "tune", certain=None if c is None else round(c, 2), vague=s["vague"])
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
def source(d: Path, s: Dict[str, Any], x: np.ndarray) -> None:
    """a new tune to hand on: everything made from the old one is thrown away"""
    write(d / "current.wav", x); s.update(ready=None, names=[], better="", insist=False, notes="", again=None, cut=False, stopped=False)
    for n in ("voice", "accepted", "listen", "clean", "try", "heard_raw", "heard_sent", *(f"better_{i}" for i in range(4))): (d / f"{n}.wav").unlink(missing_ok=True)
def ready(d: Path, s: Dict[str, Any]) -> Dict[str, Any]:
    """component1.prepare on the tune, once. What is handed on is always its repaired file; with no tune at all nothing is handed on, never the plain recording"""
    if s.get("stopped"): raise Say("We could not hear a tune, so nothing was sent to the next step. Please record it again.")
    if s.get("ready") and not s["ready"]["found"] and s.get("insist") and not s["ready"].get("sure"): s["ready"] = None      # the person says it is a tune
    if not s.get("ready"):
        t = time.time(); r = prepare(d / "current.wav", d, notes=s.get("notes") or "meant", sure=bool(s.get("insist"))); broken = r["handoff_status"] == "TECHNICAL_FAILURE" or (r["handoff_status"] == "ACCEPT_UNCHANGED" and bool(r["reason"])); found = bool(r["accepted_audio"]) and not broken      # broken: our fault, nothing was checked
        if broken: (d / "accepted.wav").unlink(missing_ok=True)
        if not found: y = clean(read(d / "current.wav"))[0]; write(d / "listen.wav", y); write(d / "clean.wav", y)      # the page never sends anybody away; whether a tune was found is said
        s["ready"] = dict(found=found, broken=broken, status=r["handoff_status"], reason=r["reason"], warnings=r["warnings"], steadied=len(r.get("steadied", [])), changed=r["handoff_status"] == "ACCEPT_PREPARED", used=r.get("notes_used", ""), other=int(r.get("other_version", 0)), sure=bool(s.get("insist"))); note(s, "prepared", took=round(time.time() - t, 1), **{k: v for k, v in s["ready"].items() if k != "warnings"}); state(d, s)
    return s["ready"]
def sound_of(raw: bytes, d: Path, name: str) -> np.ndarray:
    if raw[:4] != b"RIFF": raise Say("Please record your voice first.")
    f = d / f"{name}.wav"; f.write_bytes(raw); x, sr = _load(f); x = _to_rate(x[: int(LONGEST * sr)], sr)
    if len(x) < 2 * SR or np.abs(x).max() < .003: raise Say("We heard almost nothing. Please try again for at least two seconds, a little closer to the microphone.")
    return x
def view(d: Path, s: Dict[str, Any]) -> Dict[str, Any]:
    x = read(d / "current.wav"); n = 160; e = np.array([np.abs(z).max() if len(z) else 0 for z in np.array_split(x, n)]); return dict(id=d.name, seconds=round(len(x) / SR, 2), parts=s["parts"], whole=s["whole"], spoken=bool(s.get("spoken")), hummed=bool(s.get("hummed")), again=s.get("again"), cut=bool(s.get("cut")), poor=bool(s.get("poor")), vague=bool(s.get("vague")), stopped=bool(s.get("stopped")), shape=(e / max(1e-6, e.max())).round(2).tolist())

def ask_about(s: Dict[str, Any], x: np.ndarray) -> None:
    """did the person start again, and did the time run out in the middle of a note? Only asked, never decided here"""
    q = takes.look(x); s.update(again=q["again"], cut=bool(q["cut"] and len(x) >= (LONGEST - .3) * SR)); note(s, "takes", again=q["again"], cut=s["cut"])
def turn(d: Path, s: Dict[str, Any]) -> Dict[str, Any]:
    """the next question, one at a time and ASK at most: hum it all, the time ran out, a new start, an unclear place. The rest is dropped"""
    if s["whole"]: s.update(again=None, cut=False)
    if s["whole"] or s.get("cut") or s.get("again") or s["parts"]:
        if s.get("asked", 0) >= ASK: note(s, "not asked again", parts=s["parts"], again=s.get("again"), cut=s.get("cut")); stop = bool(s.get("vague") and s["whole"]); s.update(whole=False, cut=False, again=None, parts=[], insist=not stop, stopped=stop)      # still no tune after ASK questions: nothing is handed on unless the person says so
        else: s["asked"] = s.get("asked", 0) + 1
    state(d, s); return view(d, s)
def begin(raw: bytes) -> Dict[str, Any]:
    d = KEEP / uuid.uuid4().hex[:16]; d.mkdir(parents=True)
    try:
        x = sound_of(raw, d, "input"); write(d / "current.wav", x); u = find.unclear(x, SR); P = [[float(a), float(b)] for a, b in u["parts"]]; s = dict(began=time.time(), spoken=bool(u["share"] >= .5), parts=P, whole=bool(u["share"] >= .5 or len(P) > 2), changed=False, words_lost=False, log=[]); check_sound(s, x); no_tune(s, x); ask_about(s, x); note(s, "recorded", seconds=len(x) / SR, parts=P, share=float(u["share"])); return turn(d, s)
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
def first_take(d: Path) -> np.ndarray:
    """what was recorded first; a false start the person told us about stays silent"""
    x = _to_rate(*_load(d / "input.wav"))[: int(LONGEST * SR)]; q = state(d).get("quiet_until") if (d / "state.json").is_file() else None; return takes.silence(x, q) if q else x
def first_clean(d: Path) -> np.ndarray:
    """the first take without background noise: the words for singing. Made once"""
    f = d / "input_clean.wav"
    if not f.is_file(): write(f, clean(first_take(d))[0])
    return read(f)
def step(d: Path, what: str) -> Dict[str, Any]:
    """use: the joined version; fine: the part was fine; keep: leave everything as it is now; first: back to the first recording"""
    s = state(d); note(s, what, part=s["parts"][:1])
    if what == "use":
        if not (d / "try.wav").is_file() or "new" not in s: raise Say("Please hum that part first.")
        a, b = s["parts"].pop(0); more = s.pop("new")[1] - b; s["parts"] = [[q + more, w + more] for q, w in s["parts"]]; source(d, s, read(d / "try.wav")); s.update(changed=True, words_lost=True)
    elif what == "fine": s["parts"] = [] if s["whole"] else s["parts"][1:]; s["whole"] = False; s["insist"] = True
    elif what == "again":                                                      # yes, a false start: silent in place, same length and timing
        if not s.get("again"): raise Say("There is nothing to take out.")
        q = s["again"][1]; first = not s.get("hummed"); source(d, s, takes.silence(read(d / "current.wav"), q)); s["parts"] = [[a, b] for a, b in s["parts"] if b > q]; (d / "input_clean.wav").unlink(missing_ok=True); s.update(quiet_until=q if first else s.get("quiet_until"))
    elif what == "one": s["again"] = None
    elif what == "finished": s["cut"] = False
    elif what == "anyway": s["poor"] = False; s["asked"] = max(0, s.get("asked", 0) - 1)      # the next question was not seen yet
    elif what == "other":                                                      # the tune is wrong: the same take repaired the other way. The new file is handed on
        if not s.get("ready") or not s["ready"]["found"] or not s["ready"].get("other"): raise Say("There is no other version. Please hum the part that is wrong.")
        n = "sung" if s["ready"]["used"] == "meant" else "meant"; x, keep = read(d / "current.wav"), dict(changed=s["changed"], words_lost=s["words_lost"]); source(d, s, x); s.update(notes=n, insist=True, others=s.get("others", 0) + 1, **keep)
    elif what == "keep": s.update(parts=[], whole=False, insist=True)
    elif what == "first": source(d, s, first_take(d)); s.pop("new", None); s.update(parts=[], whole=False, changed=False, words_lost=False, hummed=False, insist=True)
    else: raise Say("Something went wrong. Please try again.")
    if what in ("keep", "fine", "first"): s["stopped"] = False      # the person decided
    s["misses"] = 0; return turn(d, s)
def whole(d: Path, raw: bytes) -> Dict[str, Any]:
    s = state(d); x = sound_of(raw, d, "whole"); source(d, s, x); s.update(parts=[], whole=False, changed=True, words_lost=True, hummed=True); check_sound(s, x); no_tune(s, x); ask_about(s, x); note(s, "hummed whole", seconds=len(x) / SR); return turn(d, s)
def options(d: Path) -> Dict[str, Any]:
    """what the person can choose to hear, best first; the plain recording is always the last. `ask`: no tune was found, please hum"""
    s = state(d); R = ready(d, s); x = read(d / "clean.wav"); L = []; why = ""; t = time.time(); hummed = bool(s.get("hummed"))
    if not R["found"] and not R["broken"] and not s.get("insist") and s.get("asked", 0) < ASK: s["asked"] = s.get("asked", 0) + 1; s["whole"] = True; note(s, "asked to hum", why=R["reason"]); state(d, s); return dict(options=[], ask=True, why=R["reason"])
    try:
        if hummed: L = [(dict(clear="Your words, extra clear", song="Your words, more like a song")[q["kind"]], q["sound"]) for q in B.words_on_tune(first_clean(d), read(d / "current.wav"))]
    except B.CanNot as e: why = str(e)
    if not L and R["found"]:
        T = np.array(json.loads((d / "component1_report.json").read_text(encoding="utf-8")).get("private", {}).get("inside_notes", []), float).reshape(-1, 3); what = "hum" if hummed else "recording"
        if len(T):
            try: L.append((f"Your {what}, in tune and natural", natural.pleasant(x, T)))
            except Exception as e: note(s, "natural voice failed", why=repr(e)[:200])
            L.append((f"Your {what}, clearly in tune", B.in_tune(x, T)))
        if R["steadied"]: L.append((f"Your {what}, small repairs", read(d / "listen.wav")))
    if not L: note(s, "no better version", why=why); state(d, s); return dict(options=[], why=why)
    L.append(("Only your hum" if hummed else "Your recording, only cleaned", x)); offer(d, s, L); note(s, "offered", names=s["names"], why=why, took=round(time.time() - t, 1)); state(d, s); return dict(options=s["names"], why=why)
def offer(d: Path, s: Dict[str, Any], L: Any) -> None:
    for i, (_, y) in enumerate(L): write(d / f"better_{i}.wav", y)
    s["names"] = [n for n, _ in L]
def ideas(d: Path) -> Dict[str, Any]:
    """three new tunes for words that were only read, made by simple rules (the trained model in ideas.py is not used until listeners prefer it). Twice at most"""
    s = state(d); k = s.get("ideas", 0); t = time.time()
    if not s.get("spoken"): raise Say("These ideas are only for words that were read.")
    if k >= 2: raise Say("These are all the ideas we have. Please hum the tune, or go on with what you have.")
    x = first_take(d)
    try: L = [(f"Idea {3 * k + i + 1}", v["sound"]) for i, v in enumerate(B.new_tunes(first_clean(d), IDEAS_BY, 3, seed=k))]
    except B.CanNot as e: raise Say(str(e))
    source(d, s, x); offer(d, s, L + [("Your recording, only cleaned", first_clean(d))]); s.update(ideas=k + 1, hummed=False, changed=False, words_lost=False, parts=[], whole=False)
    note(s, "ideas", by=IDEAS_BY, names=s["names"], took=round(time.time() - t, 1)); state(d, s); return dict(options=s["names"], more=k == 0)
def pick(d: Path, n: int) -> Dict[str, Any]:
    s = state(d); names = s.get("names", [])
    if not 0 <= n < len(names): raise Say("Please pick one of the versions.")
    y = read(d / f"better_{n}.wav"); note(s, "picked", name=names[n]); plain = n == len(names) - 1
    if names[n].startswith("Idea"): source(d, s, y); s["changed"] = True      # here the made sound is the only one that holds the tune, so it is also what is handed on
    write(d / "voice.wav", y); s.update(better="" if plain else names[n], insist=True); state(d, s); return view(d, s)
def what_next_hears(d: Path, s: Dict[str, Any]) -> Optional[list]:
    """the notes the next part's reader finds in the recording and in our file, as simple tones. Only for listening; nothing of it is handed on"""
    try:
        L = []
        for n, f in (("heard_raw", "current"), ("heard_sent", "accepted")): x = read(d / f"{f}.wav"); x = x * min(1., .98 / max(1e-9, float(np.abs(x).max()))) if f == "current" else x; T = next_reader(x); write(d / f"{n}.wav", natural.tones(T, len(x))); L.append(len(T))
        return L
    except Exception as e: note(s, "no tones", why=repr(e)[:200]); return None
def finish(d: Path) -> Dict[str, Any]:
    s = state(d); R = ready(d, s); words = "words" in s.get("better", "")
    if not (d / "voice.wav").is_file(): write(d / "voice.wav", read(d / "clean.wav"))
    x = _to_rate(*_load(d / "input.wav")); N = what_next_hears(d, s) if R["found"] else None; write(d / "first.wav", x * min(B.loud(read(d / "voice.wav")) / max(B.loud(x), 1e-6), .95 / max(float(np.abs(x).max()), 1e-6)))      # for the page only: a louder one would sound better for no good reason
    out = dict(version=VERSION, accepted_audio=str(d / "accepted.wav") if R["found"] else None, listening_audio=str(d / "voice.wav"), same_timing=not words, tune_found=R["found"], reason=R["reason"], heard_version=s.get("better", ""), tune_made_by_program=s.get("better", "").startswith("Idea"), changed=s["changed"], words_lost=s["words_lost"] or words)
    (d / "voice_page_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); note(s, "finished", **{k: v for k, v in out.items() if not k.endswith("audio")}); state(d, s); return dict(ok=True, notes=N, found=R["found"], broken=R["broken"], changed=s["changed"], better=s.get("better", ""), words=words, repaired=bool(R["found"] and R.get("changed")), other=bool(R["found"] and R.get("other") and s.get("others", 0) < 2), warnings=R["warnings"] + [UNSURE] * bool(s.get("vague")) if R["found"] else [BROKEN if R["broken"] else LOST])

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
    a = argparse.ArgumentParser(); a.add_argument("--port", type=int, default=8530); a.add_argument("--open", action="store_true"); o = a.parse_args()
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", o.port)) == 0: sys.exit(f"Port {o.port} is already in use. Try another one with --port.")
    if o.open: threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{o.port}"]).start()
    print(f"Open http://127.0.0.1:{o.port}", flush=True); uvicorn.run(app, host="127.0.0.1", port=o.port, log_level="warning")
