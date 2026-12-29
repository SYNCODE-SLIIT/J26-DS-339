"""The A or B listening test: "Which one fits better?" Pages and answers. Rules in PLAN.md (FIT TEST version 2).
The page never receives the key of a clip or a result. No name is asked; answers stay on this computer in results/pair_test/answers."""
import json, random, time, uuid, wave
from pathlib import Path
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
from fit_test import LESSONS, SID, bad
R = Path(__file__).resolve().parents[1]; CLIPS = R / "results/pair_test/clips"; ANSWERS = R / "results/pair_test/answers"
KINDS = dict(right_half=("right", "half"), right_far=("right", "far"), right_near=("right", "near"), near_whole=("near", "whole")); CLEAR = ("right_half", "right_far")

def order(singers, rng):
    """24 pairs and 4 clear ones again with A and B swapped. The expected clip is A in half of each kind; no singer twice running; a repeat at least 6 pairs later"""
    base = []
    for kind, (x, y) in KINDS.items():
        side = [True, False] * (len(singers) // 2); rng.shuffle(side); base += [dict(singer=n, kind=kind, a=x if s else y, b=y if s else x, repeat=False) for n, s in zip(singers, side)]
    who = rng.sample(list(singers), 4); again = [dict(next(t for t in base if t["singer"] == n and t["kind"] == CLEAR[i % 2])) for i, n in enumerate(who)]; again = [dict(t, a=t["b"], b=t["a"], repeat=True) for t in again]
    for _ in range(50000):
        left = base + again; out = []; at = {}
        while left:
            ok = [t for t in left if (not out or t["singer"] != out[-1]["singer"]) and (not t["repeat"] or len(out) - at.get((t["singer"], t["kind"]), 99) >= 6)]
            if not ok: break
            t = rng.choice(ok); left = [u for u in left if u is not t]; at.setdefault((t["singer"], t["kind"]), len(out)); out.append(t)
        if not left: return [dict(t) for t in out]
    raise RuntimeError("no order found")

LEAST = 9.   # fallback minimum when clip WAV headers are unavailable (tests may patch LEAST to 0)
def clip_duration(path):
    try:
        with wave.open(str(path), "rb") as w: return w.getnframes() / float(w.getframerate())
    except Exception: return 0.
def least_for(t):
    if LEAST <= 0: return 0.
    d = clip_duration(CLIPS / f"{t['singer']}_{t['a']}.wav") + clip_duration(CLIPS / f"{t['singer']}_{t['b']}.wav")
    return d if d > 0 else LEAST
def result(T):
    """first of each pair = the labelled key, or the near key against the whole step"""
    first = {(t["singer"], t["kind"]): t["chosen"] for t in T if not t["repeat"]}; n = {k: sum(first[s, q] == KINDS[k][0] for s, q in first if q == k) for k in KINDS}; same = sum(t["chosen"] == first[t["singer"], t["kind"]] for t in T if t["repeat"]); clear = sum(n[k] for k in CLEAR)
    return dict(chose_first=n, clear=clear, repeats_same=same, clips_valid_if_trained_listener=clear >= 10 and same >= 3)
def get(q): p = ANSWERS / f"{q.path_params['sid']}.json"; return (p, json.loads(p.read_text())) if SID.fullmatch(q.path_params["sid"]) and p.is_file() else (None, None)
def done(s): return sum("chosen" in t for t in s["trials"])
GONE = "This test is no longer here."
async def page(_): return FileResponse(R / "web/pair-test.html", headers={"Cache-Control": "no-store"})
async def example(q): n = q.path_params["name"]; return FileResponse(CLIPS / f"example_{n}.wav", media_type="audio/wav") if n in ("fits", "clashes") else bad("Not found.", 404)
async def start(q):
    b = await q.json()
    if b.get("lessons") not in LESSONS: return bad("Please choose one answer.")
    if not (CLIPS / "clips.json").is_file(): return bad("The clips are not ready. Run tools/pair_stimuli.py first.", 503)
    sid = uuid.uuid4().hex[:16]; ANSWERS.mkdir(parents=True, exist_ok=True); T = order([int(n) for n in json.loads((CLIPS / "clips.json").read_text())], random.Random(sid)); (ANSWERS / f"{sid}.json").write_text(json.dumps(dict(id=sid, version=2, started=time.strftime("%Y-%m-%d %H:%M"), started_s=time.time(), lessons=b["lessons"], trials=T), indent=1)); return JSONResponse(dict(id=sid, total=len(T)))
async def clip(q):
    _, s = get(q); i, side = q.path_params["i"], q.path_params["side"]
    return FileResponse(CLIPS / f"{s['trials'][i]['singer']}_{s['trials'][i][side]}.wav", media_type="audio/wav", filename="clip.wav", headers={"Cache-Control": "no-store"}) if s and i < len(s["trials"]) and side in ("a", "b") else bad("Not found.", 404)
async def choose(q):
    p, s = get(q)
    try: b = await q.json(); i, c = b.get("i"), b.get("choice")
    except Exception: print(time.strftime("%H:%M:%S"), "unreadable answer", flush=True); return bad("This answer could not be read.")
    if not s: return bad(GONE, 404)
    print(time.strftime("%H:%M:%S"), "answer", q.path_params["sid"], "pair", i, "expected", done(s), flush=True)
    if type(i) is not int or i != done(s) or i >= len(s["trials"]) or c not in ("a", "b"): return bad("Please answer the pairs in order.")
    now = time.time(); need = least_for(s["trials"][i])
    if now - s.get("last_answer", s.get("started_s", 0)) < need: return bad("That was too fast. Please listen to both A and B in full first.", 429)
    s["last_answer"] = now; t = s["trials"][i]; t.update(at=time.strftime("%H:%M:%S"), chosen=t[c], side=c, plays=[min(int(v), 99) for v in list(b.get("plays") or [])[:2]], seconds=round(min(float(b.get("seconds") or 0), 3600), 1)); end = i + 1 == len(s["trials"])
    if end: s["result"] = result(s["trials"]); s["finished"] = time.strftime("%Y-%m-%d %H:%M")
    p.write_text(json.dumps(s, indent=1)); return JSONResponse(dict(next=i + 1, done=end))
async def state(q): _, s = get(q); return JSONResponse(dict(next=done(s), total=len(s["trials"]))) if s else bad(GONE, 404)
async def forget(q):
    p, _ = get(q)
    if p: p.unlink()
    return JSONResponse({"ok": True})
routes = [Route("/pair-test", page), Route("/pair/example/{name}.wav", example), Route("/pair/start", start, methods=["POST"]), Route("/pair/{sid}/state", state), Route("/pair/{sid}/choose", choose, methods=["POST"]), Route("/pair/{sid}/{i:int}{side}.wav", clip), Route("/pair/{sid}", forget, methods=["DELETE"])]
