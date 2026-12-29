"""The one final look. Rule in PLAN.md. python tools/imitation_final.py run PART OF [dev] | score [dev]"""
import sys; from quiet_built import *; import time
SIDE = "dev" if "dev" in sys.argv else "final"; F = OUT / f"{SIDE}_final"; F.mkdir(exist_ok=True); V = dict(raw="untouched", one="1.2.0", two="2.0", three="2.3", four="2.4", two_s="2.0, silence first", gate="plain gate", gate_two="plain gate, then 2.0")
def jobs2():
    s = split(); T = s[SIDE + "_tunes"][:10]; return sorted(p for p in (OUT / SIDE).glob("*.json") if json.loads(p.read_text())["tune"] in T)[: 6 if SIDE == "dev" else None]
def run2(i, m):
    import torch; torch.set_num_threads(1); real = H.listen
    for f in jobs2()[i::m]:
        g = F / f.name
        if g.is_file(): continue
        c = json.loads(f.read_text()); y, sr, a, ok = answer(f.with_suffix(".wav")); d = F / "files" / f.stem; d.mkdir(parents=True, exist_ok=True); sf.write(d / "input.wav", y, sr, subtype="PCM_16"); x = H._to_rate(*H._load(d / "input.wav")); x = x * min(1., .98 / np.abs(x).max()); L = {k: real(x, k) for k in ("sung", "meant")}; o = dict(who=c["who"], trial=c["trial"], tune=c["tune"], notes=c["notes"], cut=a, found=ok, kind=L["sung"]["kind"], talking=L["sung"]["talking"], sung=np.c_[L["sung"]["notes"][:, :2], L["sung"]["sung"]].tolist(), meant=L["meant"]["notes"].tolist(), raw=H.next_reader(x).tolist())
        def go(src, tag, use, pauses, hear=None):
            H.listen = lambda q, *k: dict(hear or L[use]); H.PAUSES = pauses
            try: r = H.prepare(src, d / tag)
            finally: H.listen = real
            return H.next_reader(H._load(r["accepted_audio"])[0]).tolist() if r["accepted_audio"] else None
        now = "meant" if o["kind"] == "humming" else "sung"; T = L["sung"]["notes"]; o["two"] = go(d / "input.wav", "two", "sung", False); o["two_s"] = go(d / "input.wav", "two_s", "sung", True); o["three"] = o["two"] if now == "sung" else go(d / "input.wav", "three", now, False); o["four"] = o["two_s"] if now == "sung" else go(d / "input.wav", "four", now, True)
        o["one"] = H.next_reader(H.shape(x, T, H.next_reader)[0]).tolist() if o["two"] is not None else None; q = gate(x, 10.); o["gate"] = H.next_reader(q).tolist(); sf.write(d / "gate.wav", q, H.SR, subtype="PCM_16"); o["gate_two"] = go(d / "gate.wav", "gate_two", "sung", False)
        g.write_text(json.dumps(o))
def score2():
    global Q; Q = load(SIDE, F); print("expected", len(jobs2())); show(Q, V, "three"); rng = np.random.default_rng(0); W = sorted({q["who"] for q in Q}); by = lambda k, l: np.array([np.mean([f1(q[k], q[l]) for q in Q if q["who"] == w]) for w in W])
    print()
    for a, b in (("two_s", "gate"), ("two_s", "four"), ("two_s", "gate_two"), ("two_s", "two"), ("three", "raw"), ("two", "raw")):
        for l in ("sung_l", "meant_l"): g = by(a, l) - by(b, l); print(f"{V[a]} minus {V[b]}, {l[:-2]}: {g.mean():+.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)}, better for {int((g > 0).sum())} of {len(g)} people")
    e = np.array([f1(q["four"], q["sung_l"]) - f1(q["three"], q["sung_l"]) for q in Q]); print("2.4 against 2.3, recordings better by over 3:", int((e > 3).sum()), "worse:", int((e < -3).sum())); print("cut not found by loudness:", sum(not q["found"] for q in Q), "| called humming by person:", {w: sum(q["kind"] == "humming" for q in Q if q["who"] == w) for w in W}); print("by person sung 2.3 / 2.4:", {w: (round(a), round(b)) for w, a, b in zip(W, by("three", "sung_l"), by("four", "sung_l"))})
if __name__ == "__main__": score2() if sys.argv[1] == "score" else run2(int(sys.argv[2]), int(sys.argv[3]))
