"""Is the scoring honest? The same scores with a WRONG song (same length of tune, drawn at random) show what lining up alone gives for free. Also: rounding every step, no note edges. python tools/race_control.py SINGER"""
from race_today import right, hold, follow, tuning, tunes, SPLIT, OUT, STEP, m
import json, sys, numpy as np
s = sys.argv[1]; reads = {o["q"]: o for o in json.loads((OUT / f"read_{s}.json").read_text())}; G = tunes(); rng = np.random.default_rng(int(s)); R = []
def scores(o, a, c, T, t):
    seg = np.r_[0, np.cumsum(np.diff(T) != 0)]; S = range(seg[-1] + 1); md = np.array([np.median(c[seg == q]) for q in S]); f = tuning(c); own = np.round(md + f)[seg]; near = (T + np.round(np.array([np.median((c - T)[seg == q]) for q in S]))[seg])
    from scipy.signal import medfilt
    z = dict(edges_true_height=right(near, T).mean(), edges_own_height=right(own, T).mean(), each_step=right(np.round(c + f), T).mean(), each_step_smooth=right(np.round(medfilt(c, 5) + f), T).mean())
    z["app"] = right(hold(t, a["on"], a["off"], a["app"]), T).mean() if len(a["on"]) else 0.; return z
for o in json.loads((OUT / f"truth_{s}.json").read_text()):
    if o["rank"] > 3: continue
    c, T = (np.array(o[k], float) for k in ("sung", "true")); ok = np.isfinite(T); t = (np.array(o["t"]) + STEP / 2)[ok]; c, T = c[ok], T[ok]; a = reads[o["q"]]; z = {"right " + k: v for k, v in scores(o, a, c, T, t).items()}; W = []
    for w in rng.choice([i for i in G if i != o["song"]], 6, False):
        b = min((follow(c, G[w], tuning(c) + d) for d in (-.3, 0, .3)), key=lambda q: q[0]); W.append(scores(o, a, c, b[1], t))
    z.update({"wrong " + k: np.mean([x[k] for x in W]) for k in W[0]}); R.append(z)
(OUT / f"control_{s}.json").write_text(json.dumps([{k: float(v) for k, v in r.items()} for r in R]))
