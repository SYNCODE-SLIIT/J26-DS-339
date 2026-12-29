"""Every version on the cut answers. python tools/imitation_run.py run SIDE PART OF [EVERY] | score SIDE"""
import sys, os; from imitation_cut import *; sys.path.insert(0, str(R.parent / "component1_v2")); from component1 import handover as H; from component1.engine import note_chooser as NC
def one(f, d):
    y, sr, a, ok = answer(f.with_suffix(".wav")); d.mkdir(parents=True, exist_ok=True); sf.write(d / "input.wav", y, sr, subtype="PCM_16"); x = H._to_rate(*H._load(d / "input.wav")); c = json.loads(f.read_text()); o = dict(who=c["who"], trial=c["trial"], tune=c["tune"], notes=c["notes"], cut=a, found=ok, raw=H.next_reader(x).tolist()); keep = {}; real = NC.choose
    def spy(T, t, fr, v, e): keep["facts"] = NC.facts(T, t, fr, v, e).tolist(); return real(T, t, fr, v, e)
    z = x * min(1., .98 / np.abs(x).max()); NC.choose = spy; L = H.listen(z); NC.choose = real; o.update(kind=L["kind"], talking=L["talking"], sung=np.c_[L["notes"][:, :2], L["sung"]].tolist() if len(L["notes"]) else [], **keep)
    if len(L["notes"]) >= 3: M = L["notes"].copy(); M[:, 2] = L["sung"]; b, _ = real(M, *spy_args(z)); o["meant"] = b.tolist()
    else: o["meant"] = []
    old = H.listen
    for tag, T in (("two", o["sung"]), ("chosen", o["meant"])):
        if tag == "chosen" and [round(q[2]) for q in o["meant"]] == [round(q[2]) for q in o["sung"]]: o["chosen"], o["chosen_why"] = o["two"], o["two_why"]; continue      # the same notes give the same file
        G = dict(L, notes=np.array(T, float).reshape(-1, 3)); H.listen = lambda q, *k: dict(G); r = H.prepare(d / "input.wav", d / tag, notes="x", sure=True); H.listen = old; o[tag] = H.next_reader(H._load(r["accepted_audio"])[0]).tolist() if r["accepted_audio"] else None; o[tag + "_why"] = "" if r["accepted_audio"] else r["message"]
    if len(L["notes"]) >= 3: y1 = H.shape(z, np.array(o["sung"]), H.next_reader)[0]; o["one"] = H.next_reader(y1).tolist()
    else: o["one"] = None
    o["refused_now"] = L["talking"] >= H.TALKING or len(L["notes"]) < 3; o["three"] = None if o["refused_now"] else o["chosen"] if L["kind"] == "humming" else o["two"]; return o
ARGS = {}
def spy_args(z): return ARGS["t"], ARGS["f"], ARGS["v"], ARGS["e"]
_facts = NC.facts
def facts(T, t, f, v, e): ARGS.update(t=t, f=f, v=v, e=e); return _facts(T, t, f, v, e)
NC.facts = facts
def run(side, i, m, every=1):
    import torch; torch.set_num_threads(1); S = split(); P = sorted((OUT / side).glob("*.json"), key=lambda p: (S[side + "_tunes"].index(json.loads(p.read_text())["tune"]), p.name)); (OUT / f"{side}_out").mkdir(exist_ok=True)
    P = [p for p in P if S[side + "_tunes"].index(json.loads(p.read_text())["tune"]) % every == 0]
    for f in P[i::m]:
        g = OUT / f"{side}_out" / f.name
        if not g.is_file(): o = one(f, OUT / f"{side}_files" / f.stem); g.write_text(json.dumps(o))
if __name__ == "__main__": run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), *(int(q) for q in sys.argv[5:6]))
