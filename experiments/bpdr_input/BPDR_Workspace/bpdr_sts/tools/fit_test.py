"""The listening test: "Do the voice and the music fit together?" Pages and answers. Rules in PLAN.md (FIT TEST).
The page never receives the key of a clip. No name is asked; answers stay on this computer in results/fit_test/answers."""
import json, random, re, time, uuid
from pathlib import Path
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
R = Path(__file__).resolve().parents[1]; CLIPS = R / "results/fit_test/clips"; ANSWERS = R / "results/fit_test/answers"; SID = re.compile(r"^[0-9a-f]{16}$"); LESSONS = ("none", "under_1", "1_to_5", "over_5"); REPEAT = ("right", "fifth_up", "whole_step", "far"); GROUP = dict(right="right", fifth_up="near", fifth_down="near", whole_step="whole", half_step="half", far="far")

def order(clips, rng):
    """every clip once and four of them twice; the same singer never twice in a row; a repeat comes at least 6 clips later"""
    s = sorted({c["singer"] for c in clips}); rng.shuffle(s); again = [next(c for c in clips if c["singer"] == n and c["way"] == w) for n, w in zip(s, REPEAT)]
    for _ in range(20000):
        left = [dict(c, repeat=False) for c in clips] + [dict(c, repeat=True) for c in again]; out = []
        while left:
            ok = [c for c in left if not out or c["singer"] != out[-1]["singer"]]
            if not ok: break
            c = rng.choice(ok); left.remove(c); out.append(c)
        at = {}; [at.setdefault(c["file"], []).append(i) for i, c in enumerate(out)]
        if not left and all(len(v) == 1 or v[1] - v[0] >= 6 for v in at.values()):
            for v in at.values(): [out[i].update(repeat=j > 0) for j, i in enumerate(v)]
            return out
    raise RuntimeError("no order found")

def result(s):
    m = {}; first = {t["file"]: t["rating"] for t in s["trials"] if not t["repeat"]}; [m.setdefault(GROUP[t["way"]], []).append(t["rating"]) for t in s["trials"] if not t["repeat"]]; m = {k: sum(v) / len(v) for k, v in m.items()}; d = [abs(t["rating"] - first[t["file"]]) for t in s["trials"] if t["repeat"]]
    return dict(means={k: round(v, 2) for k, v in m.items()}, repeat_difference=round(sum(d) / len(d), 2), test_works=m["right"] - m["far"] >= 1 and sum(d) / len(d) <= 1)
def bad(m, code=400): return JSONResponse({"error": m}, status_code=code)
def get(q): p = ANSWERS / f"{q.path_params['sid']}.json"; return (p, json.loads(p.read_text())) if SID.fullmatch(q.path_params["sid"]) and p.is_file() else (None, None)
async def page(_): return FileResponse(R / "web/fit-test.html", headers={"Cache-Control": "no-store"})
async def example(q): p = CLIPS / f"example_{q.path_params['name']}.wav"; return FileResponse(p, media_type="audio/wav") if q.path_params["name"] in ("fits", "clashes") and p.is_file() else bad("Not found.", 404)
async def start(q):
    b = await q.json()
    if b.get("lessons") not in LESSONS: return bad("Please choose one answer.")
    if not (CLIPS / "clips.json").is_file(): return bad("The clips are not ready. Run tools/fit_stimuli.py first.", 503)
    sid = uuid.uuid4().hex[:16]; ANSWERS.mkdir(parents=True, exist_ok=True); T = order(json.loads((CLIPS / "clips.json").read_text()), random.Random(sid)); (ANSWERS / f"{sid}.json").write_text(json.dumps(dict(id=sid, version=1, started=time.strftime("%Y-%m-%d %H:%M"), lessons=b["lessons"], trials=[dict(file=c["file"], singer=c["singer"], way=c["way"], repeat=c["repeat"], rating=None) for c in T]), indent=1)); return JSONResponse(dict(id=sid, total=len(T)))
async def clip(q):
    _, s = get(q); i = q.path_params["i"]; return FileResponse(CLIPS / s["trials"][i]["file"], media_type="audio/wav", filename="clip.wav", headers={"Cache-Control": "no-store"}) if s and i < len(s["trials"]) else bad("Not found.", 404)
async def rate(q):
    p, s = get(q); b = await q.json(); i, r = b.get("i"), b.get("rating")
    if not s: return bad("This test is no longer here.", 404)
    done = sum(t["rating"] is not None for t in s["trials"])
    if type(i) is not int or i != done or i >= len(s["trials"]) or type(r) is not int or not 1 <= r <= 5: return bad("Please answer the clips in order.")
    s["trials"][i].update(rating=r, plays=min(int(b.get("plays") or 1), 99), seconds=round(min(float(b.get("seconds") or 0), 3600), 1)); end = i + 1 == len(s["trials"])
    if end: s["result"] = result(s); s["finished"] = time.strftime("%Y-%m-%d %H:%M")
    p.write_text(json.dumps(s, indent=1)); return JSONResponse(dict(next=i + 1, done=end, result=s.get("result")))
async def state(q):
    """where a half-done test goes on; says nothing about the clips or the answers"""
    _, s = get(q); return JSONResponse(dict(next=sum(t["rating"] is not None for t in s["trials"]), total=len(s["trials"]))) if s else bad("This test is no longer here.", 404)
async def forget(q):
    p, _ = get(q)
    if p: p.unlink()
    return JSONResponse({"ok": True})
routes = [Route("/fit-test", page), Route("/fit/example/{name}.wav", example), Route("/fit/start", start, methods=["POST"]), Route("/fit/{sid}/{i:int}.wav", clip), Route("/fit/{sid}/state", state), Route("/fit/{sid}/rate", rate, methods=["POST"]), Route("/fit/{sid}", forget, methods=["DELETE"])]
