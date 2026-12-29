"""Does the page's tune for sung words stay right when the note chooser changed some notes? Practice hums and test2 (both already used) where notes were changed.
sung = 2.0; mix = 2.3 as built (changed notes on exact semitones, others as sung); even = every note on its chosen semitone. Right note after the best shift of the whole tune."""
from version2 import *
from bpdr_sts.hum_tune import read_hum, HumError
P = [p for p in sorted((R / "results/version22").glob("gate_*.json")) + sorted((R / "results/version23").glob("test2_*.json"))]; S = {}
for p in P:
    q = json.loads(p.read_text())
    if not q["moved"]: continue
    A, C_, l = AR(q["inside"]), AR(q["chosen"]), AR(q["labels"][0]); o = np.abs(A[:, None, 0] - l[None, :, 0]); j, ok = o.argmin(1), o.min(1) <= .1
    if ok.sum() < 5: continue
    E = C_.copy(); E[:, 2] = np.round(E[:, 2]); r = {}
    for name, T in (("sung", A), ("mix", C_), ("even", E)):
        try: V = read_hum([dict(on=float(a), off=float(a + d), cents=100 * float(m - 69)) for a, d, m in T])["versions"]
        except HumError: V = None
        for k in ("close", "clean", "song"):
            d = np.array([n["midi"] for n in V[k]])[ok] - l[j[ok], 2] if V else np.full(ok.sum(), 99.); r[name, k] = 100 * max(np.mean(np.round(d - s) == 0) for s in range(-13, 14)) if V else 0.
    S[p.name] = (q["name"][:3], r)
who = np.array([w for w, _ in S.values()]); rng = np.random.default_rng(0); print(len(S), "hums with changed notes")
for k in ("close", "clean", "song"):
    M = {n: np.array([r[n, k] for _, r in S.values()]) for n in ("sung", "mix", "even")}
    for n in ("mix", "even"): d = M[n] - M["sung"]; g = np.array([d[who == w].mean() for w in np.unique(who)]); print(f"{k:6s} sung {M['sung'].mean():.1f} {n} {M[n].mean():.1f} | by person {g.mean():+.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)} | hums better {int((d > .1).sum())} worse {int((d < -.1).sum())}")
