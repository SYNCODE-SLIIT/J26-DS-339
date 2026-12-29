"""Sing or hum, then choose by ear. A test page of its own (port 8526); the demo app is not touched.
python tools/listen_app.py [--port 8526] [--open]
The system picks the best key itself. The person only hears the result and may ask for another version. No musical words are needed.
Recordings stay on this computer in results/listen_try and can be deleted from the page."""
from __future__ import annotations
import argparse, json, random, re, shutil, socket, sys, threading, time, uuid, webbrowser
from pathlib import Path
from typing import Any, Dict
import anyio, numpy as np, soundfile as sf, uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import game_notes, voice_package as V
from bpdr_sts.hum_tune import HumError
from tuned_mix import mix
import fit_test, pair_test, safe_mix
from bpdr_sts.preprocess import preprocess_universal_vocal
KEEP = R / "results/listen_try"; SID = re.compile(r"^[0-9a-f]{16}$"); MOST = 25 * 1024 * 1024; ONE = threading.Lock()

def _voice(d: Path) -> Any:
    x, sr = sf.read(d / "voice.wav", dtype="float32"); x = (x if x.ndim == 1 else x.mean(1))[: int(20 * sr)]; return preprocess_universal_vocal(x, int(sr))[0], int(sr)

def render(d: Path, p: Dict[str, Any], key: Any, name: str) -> None:
    """the person's own voice, unchanged, with chords in this key, tuned to the singer"""
    x, sr = _voice(d); N = [dict(on=n["on"], off=n["off"], cents=100 * (n["sung_midi"] - 69), db=n["loudness_db"]) for n in p["notes"]]
    sf.write(d / name, mix(x, sr, N, key, (p["tempo"]["bpm"], p["tempo"]["first_beat_s"]), p["tuning_semitones"])["song"], sr, subtype="PCM_16")

def work(sid: str, said: Any) -> Dict[str, Any]:
    d = KEEP / sid
    with ONE:
        t0 = time.time(); p = V.make(d / "voice.wav", kind_from_user=said)
        if p["status"] == "rejected": return dict(id=sid, state="again", message=p["message"])
        if p["status"] == "needs_tune": return dict(id=sid, state="talking")
        ways = p["key"]["choices"]; done = []
        for k in ways:
            try: render(d, p, (k["key_pc"], k["mode"]), f"version_{len(done)}.wav"); done.append(k)
            except HumError: pass
        if not done: return dict(id=sid, state="again", message="We could not find a tune in this. Please sing a little longer.")
        p["key"]["choices"] = done; p["choice"] = dict(by="system", version=0, tries=[]); (d / "package.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
        return dict(id=sid, state="listen", versions=len(done), kind=p["kind"]["value"], maybe_talking=p["kind"].get("maybe_talking", False), notes_from=p["notes_from"], best=dict(key_pc=done[0]["key_pc"], mode=done[0]["mode"]), seconds=round(time.time() - t0, 1))

def bad(m: str, code: int = 400) -> JSONResponse: return JSONResponse({"error": m}, status_code=code)
def folder(sid: str) -> Any: d = KEEP / sid; return d if SID.fullmatch(sid) and d.is_dir() else None
async def run(sid: str, said: Any) -> JSONResponse:
    try: return JSONResponse(await anyio.to_thread.run_sync(work, sid, said))
    except Exception as e: print(f"failed: {e!r}", file=sys.stderr); return bad("Something went wrong with this recording. Please try again.", 500)

async def page(_: Request) -> FileResponse: return FileResponse(R / "web/listen.html", headers={"Cache-Control": "no-store"})
async def record(q: Request) -> JSONResponse:
    raw = b""
    async for part in q.stream():
        raw += part
        if len(raw) > MOST: return bad("This file is too big. Please use one under 25 MB.", 413)
    if raw[:4] != b"RIFF": return bad("Please record your voice first.")
    sid = uuid.uuid4().hex[:16]; d = KEEP / sid; d.mkdir(parents=True); (KEEP / ".gitignore").write_text("*\n"); (d / "voice.wav").write_bytes(raw); return await run(sid, None)
async def sang(q: Request) -> JSONResponse: return await run(q.path_params["sid"], "singing") if folder(q.path_params["sid"]) else bad("That recording is no longer here.", 404)
async def sound(q: Request) -> Any:
    d = folder(q.path_params["sid"]); f = d and d / f"{q.path_params['name']}.wav"; return FileResponse(f, media_type="audio/wav", headers={"Cache-Control": "no-store"}) if f and re.fullmatch(r"version_[0-2]|own|two_[ab]", q.path_params["name"]) and f.is_file() else bad("Not found.", 404)
async def own_key(q: Request) -> JSONResponse:
    d = folder(q.path_params["sid"]); b = await q.json()
    if not d or not (d / "package.json").is_file(): return bad("That recording is no longer here.", 404)
    if b.get("key_pc") not in range(12) or b.get("mode") not in ("major", "minor"): return bad("Please choose a key.")
    try: await anyio.to_thread.run_sync(render, d, json.loads((d / "package.json").read_text(encoding="utf-8")), (int(b["key_pc"]), b["mode"]), "own.wav"); return JSONResponse({"ok": True})
    except HumError as e: return bad(str(e), 422)
async def choose(q: Request) -> JSONResponse:
    """keeps what the person chose; the key in the package follows it"""
    d = folder(q.path_params["sid"]); b = await q.json()
    if not d or not (d / "package.json").is_file(): return bad("That recording is no longer here.", 404)
    p = json.loads((d / "package.json").read_text(encoding="utf-8")); v = b.get("version"); tries = [int(i) for i in b.get("tries", [])[:100] if i in (0, 1, 2)]
    if v == "own" and b.get("key_pc") in range(12) and b.get("mode") in ("major", "minor"): k, how = dict(key_pc=b["key_pc"], mode=b["mode"]), "user_named"
    elif type(v) is int and 0 <= v < len(p["key"]["choices"]): k, how = p["key"]["choices"][v], "user_by_ear"
    else: return bad("Please choose a version.")
    p["key"].update(tonic_pc=int(k["key_pc"]), mode=k["mode"], source=how, major_tonic_pc=int((k["key_pc"] + 3 * (k["mode"] == "minor")) % 12)); p["key"]["system_guess"] = p["key"].get("system_guess") or {x: p["key"]["choices"][0][x] for x in ("key_pc", "mode")}; p["choice"] = dict(by=how, version=v, tries=tries); (d / "package.json").write_text(json.dumps(p, indent=1), encoding="utf-8"); return JSONResponse({"ok": True})
async def talked(q: Request) -> JSONResponse:
    """the person says it was talking: the next parts must not take its notes for a tune"""
    d = folder(q.path_params["sid"])
    if not d or not (d / "package.json").is_file(): return bad("That recording is no longer here.", 404)
    p = json.loads((d / "package.json").read_text(encoding="utf-8")); p["kind"] = dict(p["kind"], value="speech", confidence=1., source="user", maybe_talking=False, system_guess=p["kind"]["value"]); p["status"] = "needs_tune"; p["message"] = "The user says this was talking. Its notes are only the melody of speech."; p.pop("choice", None); p["warnings"] = [w for w in p.get("warnings", []) if not w.startswith("This may be talking")]; (d / "package.json").write_text(json.dumps(p, indent=1), encoding="utf-8"); return JSONResponse(dict(id=q.path_params["sid"], state="talking"))
def two_ways(d: Path) -> Dict[str, Any]:
    """the first version in full and without its risky notes, as A and B in a random order. The page is told which is which only after the answer."""
    with ONE:
        p = json.loads((d / "package.json").read_text(encoding="utf-8")); k = p["key"]["choices"][0]; x, sr = _voice(d); N = [dict(on=n["on"], off=n["off"], cents=100 * (n["sung_midi"] - 69), db=n["loudness_db"]) for n in p["notes"]]
        m = safe_mix.two(x, sr, N, (k["key_pc"], k["mode"]), (p["tempo"]["bpm"], p["tempo"]["first_beat_s"]), p["tuning_semitones"]); s = random.choice("ab"); r = dict(safe=s, left_out=m["left_out"], notes=m["notes"], cut=safe_mix.CUT, choice=None)
        for q in "ab": sf.write(d / f"two_{q}.wav", m["safe" if q == s else "full"], sr, subtype="PCM_16")
        (d / "compare.json").write_text(json.dumps(r)); return dict(same=m["left_out"] == 0)
async def compare(q: Request) -> JSONResponse:
    d = folder(q.path_params["sid"])
    if not d or not (d / "package.json").is_file(): return bad("That recording is no longer here.", 404)
    try: return JSONResponse(await anyio.to_thread.run_sync(two_ways, d))
    except Exception as e: print(f"failed: {e!r}", file=sys.stderr); return bad("We could not make the two versions. Please try again.", 500)
async def compared(q: Request) -> JSONResponse:
    """keeps the answer beside the recording (deleted with it), then says which version was which"""
    d = folder(q.path_params["sid"]); f = d and d / "compare.json"
    if not f or not f.is_file(): return bad("That recording is no longer here.", 404)
    try: c = (await q.json()).get("choice")
    except Exception: c = None
    if c not in ("a", "b", "same"): return bad("Please choose one answer.")
    r = json.loads(f.read_text()); r["choice"] = r["choice"] or c; f.write_text(json.dumps(r)); return JSONResponse(dict(safe=r["safe"], choice=r["choice"], left_out=r["left_out"], notes=r["notes"]))
async def forget(q: Request) -> JSONResponse:
    d = folder(q.path_params["sid"])
    if d: shutil.rmtree(d)
    return JSONResponse({"ok": True})

app = Starlette(routes=fit_test.routes + pair_test.routes + [Route("/", page), Route("/api/record", record, methods=["POST"]), Route("/api/{sid}/singing", sang, methods=["POST"]), Route("/api/{sid}/talking", talked, methods=["POST"]), Route("/api/{sid}/compare", compare, methods=["POST"]), Route("/api/{sid}/compared", compared, methods=["POST"]), Route("/api/{sid}/key", own_key, methods=["POST"]), Route("/api/{sid}/choose", choose, methods=["POST"]), Route("/api/{sid}/{name}.wav", sound), Route("/api/{sid}", forget, methods=["DELETE"])], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])])

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--port", type=int, default=8526); a.add_argument("--open", action="store_true"); a = a.parse_args(); url = f"http://127.0.0.1:{a.port}"
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0: sys.exit(f"Port {a.port} is already in use. The page may already be open at {url}")
    from bpdr_sts.full_speed import full_speed
    full_speed(); threading.Thread(target=game_notes.warm, daemon=True).start()
    if a.open: threading.Timer(3, lambda: webbrowser.open(url)).start()
    print("Open", url, flush=True); uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
