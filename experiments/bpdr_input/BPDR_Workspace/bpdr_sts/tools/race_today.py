"""Today's app on the 4 build singers, against the correct notes. python tools/race_today.py"""
from race_truth import *
def hold(t, on, off, v): j = np.searchsorted(on, t, "right") - 1; return np.where((j >= 0) & (t < np.array(off)[np.clip(j, 0, None)] + .04), np.array(v, float)[np.clip(j, 0, None)], np.nan)
def right(pred, true):
    """right note at each step; the whole tune may be higher or lower; no note = wrong"""
    d = pred - true; f = d[np.isfinite(d)]
    if len(f) < 5: return np.zeros(len(d), bool)
    z = np.exp(2j * np.pi * f).mean(); fr = np.angle(z) / 2 / np.pi; r = np.round(d - fr); g = r[np.isfinite(r)]; return r == collections.Counter(g.tolist()).most_common(1)[0][0]
m = lambda Q, k: round(100 * float(np.mean([r[k] for r in Q])), 1)
if __name__ == "__main__":
    R = []; refused = 0
    for s in SPLIT["build"]:
        reads = {o["q"]: o for o in json.loads((OUT / f"read_{s}.json").read_text())}
        for o in json.loads((OUT / f"truth_{s}.json").read_text()):
            t = np.array(o["t"]) + STEP / 2; c, T = (np.array(o[k], float) for k in ("sung", "true")); ok = np.isfinite(T); c, T, t = c[ok], T[ok], t[ok]; a = reads.get(o["q"]); e = np.abs(c - T); seg = np.r_[0, np.cumsum(np.diff(T) != 0)]; near = T + np.round(np.array([np.median((c - T)[seg == q]) for q in range(seg[-1] + 1)]))[seg]
            w = np.array([abs(np.median((c - T)[seg == q])) for q in range(seg[-1] + 1)]); z = dict(q=o["q"], s=s, rank=o["rank"], n_true=int(seg[-1] + 1), off_med=float(np.median(w)), off50=float((w > .5).mean()), off100=float((w > 1).mean()), edges=float(right(near, T).mean()))
            if a and len(a["on"]): f = tuning(np.array(a["semis"])); app = hold(t, a["on"], a["off"], a["app"]); pl = hold(t, a["on"], a["off"], np.round(np.array(a["semis"]) + f)); A, P = right(app, T), right(pl, T); z.update(app=float(A.mean()), plain=float(P.mean()), heard=float(np.isfinite(app).mean()), n_app=len(a["on"]), broken=float((P & ~A).sum() / max(1, P.sum())))
            else: z.update(app=0., plain=0., heard=0., n_app=0, broken=0.); refused += 1
            R.append(z)
    m = lambda Q, k: round(100 * float(np.mean([r[k] for r in Q])), 1)
    def show(n, Q): print(f"{n:16s} n={len(Q):2d} | sung off: typical {100 * np.median([r['off_med'] for r in Q]):.0f} cents, >50c {m(Q, 'off50')}%, >100c {m(Q, 'off100')}% | APP {m(Q, 'app')} plain {m(Q, 'plain')} perfect edges {m(Q, 'edges')} | time with a note {m(Q, 'heard')} | notes {np.mean([r['n_app'] for r in Q]):.0f} of {np.mean([r['n_true'] for r in Q]):.0f} | app breaks {m(Q, 'broken')}% of plain's right")
    good = [r for r in R if r["rank"] <= 3]; print("refused by app", refused, "| right song first:", sum(r["rank"] == 1 for r in R), "of", len(R), "| in first 3:", len(good)); show("all", R); show("sure tune", good); [show("singer " + s, [r for r in good if r["s"] == s]) for s in SPLIT["build"]]
    d = np.array([np.mean([r["edges"] - r["app"] for r in good if r["s"] == s]) for s in SPLIT["build"]]); d2 = np.array([np.mean([r["app"] - r["plain"] for r in good if r["s"] == s]) for s in SPLIT["build"]])
    for n, x in (("perfect edges minus app", d), ("app minus plain", d2)): print(n, np.round(100 * x, 1), "spread between singers", round(100 * x.std(ddof=1), 1), "-> with 6 singers a gain must be about", round(100 * (2.57 + .92) * x.std(ddof=1) / 6 ** .5, 1), "points to show clearly")
    (OUT / "today_build.json").write_text(json.dumps(R, indent=1))
