"""The last check of the finished 2.4 on the five closed tunes. Rule in PLAN.md. run PART OF [dev] | score [dev]"""
import sys; from quiet_built import *
SIDE = "dev" if "dev" in sys.argv else "final"; F = OUT / f"{SIDE}_last"; F.mkdir(exist_ok=True); s_ = split()
J = sorted(p for p in (OUT / SIDE).glob("*.json") if (json.loads(p.read_text())["tune"] in s_["final_tunes"][10:] if SIDE == "final" else p.stem in ("s04_43", "s14_6", "s02_10", "s15_1")))
def run3(i, m):
    import torch; torch.set_num_threads(1)
    for f in J[i::m]:
        g = F / f.name
        if g.is_file(): continue
        c = json.loads(f.read_text()); y, sr, a, ok = answer(f.with_suffix(".wav")); d = F / "files" / f.stem; d.mkdir(parents=True, exist_ok=True); sf.write(d / "input.wav", y, sr, subtype="PCM_16"); x = H._to_rate(*H._load(d / "input.wav")); x = x * min(1., .98 / np.abs(x).max()); o = dict(who=c["who"], trial=c["trial"], tune=c["tune"], notes=c["notes"], raw=H.next_reader(x).tolist(), gate=H.next_reader(gate(x, 10.)).tolist())
        for tag, on in (("three", False), ("four", True)): H.PAUSES = on; r = H.prepare(d / "input.wav", d / tag); o[tag] = H.next_reader(H._load(r["accepted_audio"])[0]).tolist() if r["accepted_audio"] else None; o[tag + "_say"] = r["message"]; o["few"] = len(r.get("private", {}).get("inside_notes", [])) < 3
        g.write_text(json.dumps(o))
def score3():
    Q = load(SIDE, F); print("expected", len(J)); rng = np.random.default_rng(0); W = sorted({q["who"] for q in Q}); by = lambda k, l: np.array([np.mean([f1(q[k], q[l]) for q in Q if q["who"] == w]) for w in W])
    for l in ("sung_l", "meant_l"):
        print(l[:-2], {k: round(float(by(k, l).mean()), 1) for k in ("raw", "gate", "three", "four")})
        for b in ("gate", "three", "raw"): g = by("four", l) - by(b, l); print(f"   2.4 minus {b}: {g.mean():+.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)}, better for {int((g > 0).sum())} of {len(g)}")
    print("refused 2.3 / 2.4:", sum(q["three"] is None for q in Q), sum(q["four"] is None for q in Q), "| recordings, 2.4 against 2.3: better", sum(f1(q["four"], q["sung_l"]) > f1(q["three"], q["sung_l"]) + 3 for q in Q), "worse", sum(f1(q["four"], q["sung_l"]) < f1(q["three"], q["sung_l"]) - 3 for q in Q))
if __name__ == "__main__": score3() if sys.argv[1] == "score" else run3(int(sys.argv[2]), int(sys.argv[3]))
