"""Pilot, idea 3: play k backings, the person picks by ear. Which k? python tools/idea_ear.py
'ours' = the set whose best member is expected to agree most with the true reading. 'most likely' = the k most likely different ones. 'random' = any k.
Simulated ear: hears only how well a backing fits the tune the person MEANT (never the right chords), with noise s on that fit; s = 0 perfect, large = guessing.
Rules set before running, k = 3: ours over most likely at least 2 points; perfect ear with ours over the best guess at least 5 points; both intervals above zero."""
import json, pickle, itertools, numpy as np, reader_data as RD
O = RD.R / "results/race/ideas"; R = [r for p in sorted(O.glob("readings_?.pkl")) for r in pickle.loads(p.read_bytes())]; so = np.array([r["song"] for r in R]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); N = np.array([(so == x).sum() for x in u])
ci = lambda d: (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / N[ix].sum(1), [2.5, 97.5])]).round(1).tolist()
TR = np.array([[(n - c % 12) % 12 in ((0, 3, 7) if c >= 12 else (0, 4, 7)) for n in range(12)] for c in range(24)]); rng = np.random.default_rng(1); S_ = (0., .05, .1, .2, 9.); out = {}; base = []; al = {}
for r in R:
    C, P, g, tune = r["C"], r["P"], r["g"], r["tune"]; same = (C == g).mean(1); k_ = tune >= 0; fit = np.array([TR[c[k_], tune[k_]].mean() for c in C]); A = (C[:, None] == C[None]).mean(2); order = np.argsort(-P); base.append(same[order[0]]); ds = []
    for i in order:
        if all(A[i, j] < .95 for j in ds): ds.append(int(i))
    for k in (2, 3, 4):
        n = min(k, len(ds)); best = max(itertools.combinations(ds, n), key=lambda q: P @ A[:, list(q)].max(1)); sets = dict(ours=list(best), likely=ds[:n], random=[int(x) for x in rng.choice(ds, n, False)])
        for m, q in sets.items():
            al.setdefault((k, m, "cheat"), []).append(same[q].max())
            for s in S_: z = fit[q][None] + rng.normal(0, 1, (200, n)) * s; al.setdefault((k, m, s), []).append(same[np.array(q)[z.argmax(1)]].mean())
base = np.array(base); al = {k: np.array(v) for k, v in al.items()}; print(len(R), "hums | best guess", round(100 * base.mean(), 1))
for k in (2, 3, 4):
    print(f"\n{k} backings            perfect ear | noise .05 | .1 | .2 | guessing | (cheat: knows the chords)")
    for m in ("ours", "likely", "random"): print(f"  {m:8s}", *[f"{100 * al[k, m, s].mean():8.1f}" for s in S_], f"{100 * al[k, m, 'cheat'].mean():10.1f}")
    for s in S_[:4]: out[f"{k}|{s}"] = dict(ours_minus_likely=ci(al[k, "ours", s] - al[k, "likely", s]), ours_minus_best_guess=ci(al[k, "ours", s] - base)); print("   ear noise", s, "ours - likely", out[f"{k}|{s}"]["ours_minus_likely"], "| ours - best guess", out[f"{k}|{s}"]["ours_minus_best_guess"])
(O / "ear.json").write_text(json.dumps(out, indent=1))
