"""The whole component: how much of the written tune the next part's reader hears. python tools/weak_end.py FOLDER"""
import collections, json, sys
from pathlib import Path
import numpy as np
from race_today import right, hold
N = dict(raw="untouched", sung="2.4 as it is", meant="2.4, chooser on"); G = {n: collections.defaultdict(list) for n in N}
for p in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.loads(Path(f"results/race/parts2/{p.name}").read_text()); q = json.loads(p.read_text()); k = np.array(r["t"]) < 12; t = np.array(r["t"])[k]; num = lambda v: np.array([np.nan if a is None else a for a in v], float)[k]; true = num(r["true"]); ok = np.isfinite(true)
    if r["rank"] != 1: continue
    for n in N:
        T = np.array(q[n], float).reshape(-1, 3); h = hold(t, T[:, 0], T[:, 0] + T[:, 1], T[:, 2]) if len(T) else np.full(len(t), np.nan); G[n][r["s"]].append((100 * right(h, true)[ok].mean(), 100 * np.mean([right(h, num(d["true"]))[ok].mean() for d in r["decoys"]])))
for n, g in G.items(): M = np.array([np.mean(v, 0) for v in g.values()]); print(f"{N[n]:16} {sum(map(len, g.values()))} clips | right {M[:, 0].mean():.1f} | wrong song {M[:, 1].mean():.1f} | lift {(M[:, 0] - M[:, 1]).mean():.1f} | right by singer {dict(zip(g, M[:, 0].round(0).tolist()))}")
