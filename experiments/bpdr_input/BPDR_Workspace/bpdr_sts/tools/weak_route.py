"""Does the note chooser help untrained singers? Rule in PLAN.md (2.5). python tools/weak_route.py NOTES_FOLDER TRUTH_FOLDER"""
import collections, json, sys
from pathlib import Path
import numpy as np
from race_today import right, hold
def run(notes, truth):
    G = collections.defaultdict(list)
    for p in sorted(Path(truth).glob("*.json")):
        r = json.loads(p.read_text()); g = Path(notes) / p.name
        if not isinstance(r, dict) or "decoys" not in r or not g.is_file(): continue
        q = json.loads(g.read_text())
        if q["kind"] == "error" or r.get("rank", 1 if r["cost"] < r["next"] else 2) != 1: continue
        T = np.array(q["T"]); k = np.array(r["t"]) < min(12., T[-1, 0] + T[-1, 1] + .5); t = np.array(r["t"])[k]; num = lambda v: np.array([np.nan if a is None else a for a in v], float)[k]; true = num(r["true"]); ok = np.isfinite(true); P = {n: hold(t, T[:, 0], T[:, 0] + T[:, 1], np.round(v)) for n, v in (("sung", q["sung"]), ("meant", T[:, 2]))}
        if ok.sum() < 20: continue
        R = {n: right(p_, true) for n, p_ in P.items()}; W = {n: np.mean([right(p_, num(d["true"]))[ok].mean() for d in r["decoys"]]) for n, p_ in P.items()}; G[r["s"]].append([100 * R["sung"][ok].mean(), 100 * R["meant"][ok].mean(), 100 * W["sung"], 100 * W["meant"], (R["meant"] & ~R["sung"])[ok].sum(), (R["sung"] & ~R["meant"])[ok].sum()])
    M = np.array([np.mean(v, 0) for v in G.values()]); S = np.array([np.sum(v, 0) for v in G.values()]); lift = (M[:, 1] - M[:, 3]) - (M[:, 0] - M[:, 2]); rng = np.random.default_rng(0)
    print(sum(map(len, G.values())), "recordings,", len(G), "singers | right: rounding %.1f chooser %.1f | wrong song: %.1f %.1f | lift %.1f %.1f" % (*M[:, :4].mean(0), (M[:, 0] - M[:, 2]).mean(), (M[:, 1] - M[:, 3]).mean()))
    print("more lift", lift.mean().round(1), np.percentile(lift[rng.integers(0, len(lift), (4000, len(lift)))].mean(1), [2.5, 97.5]).round(1), "by singer", dict(zip(G, lift.round(1).tolist())), "| gained", int(S[:, 4].sum()), "broken", int(S[:, 5].sum()), "ratio", round(S[:, 4].sum() / max(1, S[:, 5].sum()), 2))
if __name__ == "__main__": run(*sys.argv[1:3])
