"""Where our notes and GAME's differ on the 4 development singers. Looks only, changes nothing. python tools/why_game.py GAME_DIR"""
import sys; G_ = sys.argv[1]
src = open(__file__.replace("why_game", "game_compare"), encoding="utf8").read().replace("\nmain(Path(sys.argv[1]))", ""); exec(compile(src, "game_compare", "exec"))
torch.set_num_threads(4); G = Path(G_); Hd = heard(); E = {Path(k).stem: v for k, v in json.loads((G / "edges.json").read_text()).items() if Path(k).parent.name == "build"}; P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; Z = {"ours": [], "GAME": []}; W_ = []
for r in P:
    h = Hd[r["q"]]; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); t = t[ok]; T = np.array(r["true"], float)[ok]; seg = np.array(r["seg"])[ok]; dt = np.median(np.diff(t)); span = len(t) * dt; Y = {}
    for n, N in (("ours", H.with_pitch(E[r["q"]], h["t"], h["f"], h["v"], h["e"])), ("GAME", read(G / "out_build" / f"{r['q']}.csv", h))):
        on = np.array([q["on"] for q in N]); off = np.array([q["off"] for q in N]); m = np.array([q["cents"] for q in N]) / 100 + 69; y = np.array(hold(t, on, off, np.round(m + tuning(m))), float); Y[n] = y; s = np.unique(seg); st = np.array([t[seg == q][0] for q in s]); miss = np.mean([not (np.abs(on - a) < .12).any() for a in st]); extra = np.mean([not (np.abs(st - a) < .12).any() for a in on if t[0] - .1 < a < t[-1] + .1]); cut = np.mean([len({float(v) for v in y[seg == q] if np.isfinite(v)}) > 1 for q in s])
        d = off - on; Z[n].append((r["s"], len(on) / span, len(s) / span, np.median(d), np.mean(d < .12), 100 * miss, 100 * extra, 100 * cut, 100 * np.mean(~np.isfinite(y))))
    a, b = right(Y["ours"], T), right(Y["GAME"], T); W_.append((r["s"], np.mean(a & ~b.astype(bool)) if a.dtype == bool else np.mean((a > 0) & (b <= 0)), np.mean((b > 0) & (a <= 0)), *[np.mean((b > 0) & (a <= 0) & k) for k in (~np.isfinite(Y["ours"]), np.abs(Y["ours"] - Y["GAME"]) == 1, np.abs(Y["ours"] - Y["GAME"]) == 2, np.abs(Y["ours"] - Y["GAME"]) > 2)]))
f = lambda v: np.mean([np.array([q[1:] for q in v if q[0] == s], float).mean(0) for s in sorted({q[0] for q in v})], 0)
print("                notes/s true/s  middle length  under 0.12 s  starts missed %  extra starts %  true notes cut up %  silent %"); [print(f"{n:6s}", np.round(f(v), 2)) for n, v in Z.items()]
print("time right only ours / only GAME; of GAME's: we silent, 1, 2, more semitones apart (%)", np.round(100 * f(W_), 1))
