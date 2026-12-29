"""Checks after Test K, no training. python tools/key_checks.py labels | build | semitone GAME_DIR"""
from song_key import *
def mod(v): return dict(zip(range(12), np.bincount(np.array(v) % 12, minlength=12)))
w = sys.argv[1]; torch.set_num_threads(2)
if w == "labels":
    V, _ = voices(); R = A.load(); c = lambda N: np.array([chances(R, N)[RM == q].sum() for q in range(12)]); print("voice's own class minus song class", mod([v["B"] - v["A"] for v in V])); P = [c(v["N"][0]) for v in V]; print("judge minus song class            ", mod([int(p.argmax()) - v["A"] for p, v in zip(P, V)]), "| in the first 3:", round(100 * np.mean([v["A"] in np.argsort(-p)[:3] for p, v in zip(P, V)]), 1))
    M_ = [r for p in sorted(O.glob("mir_?.pkl")) for r in pickle.loads(p.read_bytes()) if len(r["N"]) >= 5]; P = [c(r["N"]) for r in M_]; print("MIR-1K: judge minus band class    ", mod([int(p.argmax()) - r["true"] for p, r in zip(P, M_)]), "| in the first 3:", round(100 * np.mean([r["true"] in np.argsort(-p)[:3] for p, r in zip(P, M_)]), 1), "of", len(M_))
if w == "build":
    R = A.load(); Ms, cut = finders(); Hd = heard(); P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; L = []
    for r in P:
        T = np.array(r["true"], float); s = np.array(r["sung"], float); ok = np.isfinite(s) & np.isfinite(T); h = np.bincount(np.round(T[ok]).astype(int) % 12, minlength=12).astype(float); L.append((r["s"], read(Ms, cut, Hd[r["q"]])[0], SL.cls(SL.key(h)[0])))
    old = R.keys; ss = np.array([q[0] for q in L])
    for arm in ("today", "A", "B", "C"):
        if arm != "today": R.keys = [];  [R.keys.append((lambda m, p: (m.load_state_dict(torch.load(p, weights_only=True)), m.eval())[1])(KJ.KeyJudge(), p)) for p in sorted(O.glob(f"judge_{arm}_?.pt"))]
        P_ = [np.array([chances(R, N)[RM == q].sum() for q in range(12)]) for _, N, _ in L]; o = np.array([int(p.argmax()) == y for p, (_, _, y) in zip(P_, L)], float); o3 = np.array([y in np.argsort(-p)[:3] for p, (_, _, y) in zip(P_, L)], float); f = lambda v: 100 * np.mean([v[ss == s].mean() for s in np.unique(ss)]); print(f"{arm:6s} true tune's key class right {f(o):.1f} | in the first 3 {f(o3):.1f}", flush=True)
if w == "semitone":
    from game_read import read as gread
    G = Path(sys.argv[2]); Hd = heard(); E = {Path(k).stem: v for k, v in json.loads((G / "edges.json").read_text()).items() if Path(k).parent.name == "build"}; P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; rows = []; S_ = {n: [] for n in ("ours", "ours, weighted tuning", "GAME", "GAME, weighted tuning")}
    def wt(N): m = np.array([n["cents"] for n in N]) / 100 + 69; d = np.array([min(n["off"] - n["on"], 1) for n in N]); return m, -np.angle((d * np.exp(2j * np.pi * m)).sum()) / (2 * np.pi)
    for r in P:
        h = Hd[r["q"]]; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); t = t[ok]; T = np.array(r["true"], float)[ok]; WR = [np.array(q["true"], float)[ok] for q in r["decoys"]]; Y = {}; tu = {}
        for n, N in (("ours", H.with_pitch(E[r["q"]], h["t"], h["f"], h["v"], h["e"])), ("GAME", gread(G / "out_build" / f"{r['q']}.csv", h))):
            on, off = [q["on"] for q in N], [q["off"] for q in N]; m, a = wt(N); tu[n] = (float(tuning(m)), float(a))
            for lab, z in ((n, tu[n][0]), (n + ", weighted tuning", a)): y = np.array(hold(t, on, off, np.round(m + z)), float); Y[lab] = y; S_[lab].append((r["s"], 100 * right(y, T).mean(), 100 * (right(y, T).mean() - np.mean([right(y, q).mean() for q in WR]))))
        d = Y["ours"] - Y["GAME"]; g = (np.array(right(Y["GAME"], T)) > 0) & (np.array(right(Y["ours"], T)) <= 0) & (np.abs(d) == 1); rows.append((r["q"], 100 * g.mean(), float(np.sign(d[g]).mean()) if g.any() else 0., *tu["ours"], *tu["GAME"]))
    rows.sort(key=lambda q: -q[1]); tot = sum(q[1] for q in rows); print("share of the one-semitone cases in the 5 / 10 worst of", len(rows), "recordings:", round(100 * sum(q[1] for q in rows[:5]) / tot), "/", round(100 * sum(q[1] for q in rows[:10]) / tot), "%"); [print(f"{q[0][:32]:32s} {q[1]:5.1f}% sign {q[2]:+.2f} | tuning ours {q[3]:+.2f} weighted {q[4]:+.2f} | GAME {q[5]:+.2f} weighted {q[6]:+.2f}") for q in rows[:10]]
    ss = np.array([q[0] for q in S_["ours"]]); [print(f"{n:24s} right {np.mean([np.array([q[1] for q in v])[ss == s].mean() for s in np.unique(ss)]):.1f} lift {np.mean([np.array([q[2] for q in v])[ss == s].mean() for s in np.unique(ss)]):.1f}") for n, v in S_.items()]
