"""Scores tools/chain_run.py by the rule in PLAN.md 2.6. python tools/chain_score.py FOLDER"""
import collections, json, sys
from pathlib import Path
import numpy as np
from race_today import right, hold
def key(pred, true):
    """how much higher the whole clip is than the written tune: one answer for the clip, found as in `right`"""
    d = pred - true; f = d[np.isfinite(d)]
    if len(f) < 5: return None
    fr = np.angle(np.exp(2j * np.pi * f).mean()) / 2 / np.pi; g = np.round(f - fr); return fr, collections.Counter(g.tolist()).most_common(1)[0][0]
same = lambda m, true, K: np.round(m - true - K[0]) == K[1]
G = {n: collections.defaultdict(list) for n in ("before", "after")}; C = collections.Counter(); slides = []
for p in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.loads(Path(f"results/race/parts2/{p.name}").read_text()); q = json.loads(p.read_text())
    if not isinstance(r, dict) or r.get("rank") != 1: continue
    t = np.array(r["t"]); u = t < 12; t = t[u]; num = lambda v: np.array([np.nan if a is None else a for a in v], float)[u]; true = num(r["true"]); ok = np.isfinite(true)
    if ok.sum() < 20: continue
    for n in G:
        T = np.array(q[n], float).reshape(-1, 3); h = hold(t, T[:, 0], T[:, 0] + T[:, 1], T[:, 2]) if len(T) else np.full(len(t), np.nan); g = right(h, true); extra = 0; K = key(h, true); keep = K
        for a, d, m in T:
            k = (t >= a - .04) & (t < a + d + .04) & ok
            if K and k.any() and same(m, true[k], K).mean() < .5: extra += 1
        G[n][r["s"]].append((100 * g[ok].mean(), 100 * np.mean([right(h, num(d["true"]))[ok].mean() for d in r["decoys"]]), len(T), extra))
    C["inside notes before"] += len(q["before_T"] or []); C["inside notes after"] += len(q["after_T"] or [])
    ct = np.array(q["chart"]["times"]); cf = np.array([np.nan if v is None else v for v in q["chart"]["f0_hz"]], float); cp = 69 + 12 * np.log2(cf / 440)
    for (a, d, m), s in zip(q["after_T"] or [], q["after_sung"] or []):
        f = lambda b, e: np.nanmedian(cp[(ct >= a + b * d) & (ct < a + e * d)]) if np.isfinite(cp[(ct >= a + b * d) & (ct < a + e * d)]).any() else np.nan
        b, e = f(0, .3), f(.7, 1.01); k = (t >= a + .04) & (t < a + d) & ok
        if keep and k.sum() >= 2 and np.isfinite(b + e) and abs(e - b) > 1.5: slides.append([same(np.round(z), true[k], keep).mean() for z in (s, m, e, b)])
M = {n: {s: np.mean(v, 0) for s, v in g.items()} for n, g in G.items()}
for n in G: A = np.array(list(M[n].values())); print(f"{n:7} {sum(map(len, G[n].values()))} clips | right {A[:, 0].mean():.1f} | wrong song {A[:, 1].mean():.1f} | lift {(A[:, 0] - A[:, 1]).mean():.1f} | notes a clip {A[:, 2].mean():.1f} | extra {A[:, 3].mean():.2f}")
print("change in right by singer", {s: round(float(M["after"][s][0] - M["before"][s][0]), 1) for s in M["before"]}); print(dict(C))
if slides: print(len(slides), "sliding notes | right: middle %.0f, chosen %.0f, end %.0f, start %.0f" % tuple(100 * np.mean(slides, 0)))
