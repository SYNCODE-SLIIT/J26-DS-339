"""Secondary check for the paper, saved results only: every reader gets ITS OWN best constant shift per recording (-2..2 semitones round the locked one). Locked scores stay the result."""
import sys; from pathlib import Path
R0 = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R0 / "tools"), str(R0 / "src")]; sys.argv = ["x", "none"]
from version2 import *
rng = np.random.default_rng(0)
for t, d, g, K, last in (("Test 3", "version2", "test_*.json", ("before", "ours", "two"), "two"), ("Test 4", "version23", "test2_*.json", ("before", "ours", "two", "routed"), "routed")):
    Q = [(json.loads(p.read_text()), json.loads((R / "results/paper_controls" / p.name).read_text())) for p in sorted((R / "results" / d).glob(g))]; who = np.array([q["name"][:3] for q, _ in Q]); V = {}
    def best(N, l):
        N = whole(AR(N)); return max(f1(np.c_[N[:, :2], N[:, 2] + s], l) for s in range(-2, 3)) if len(N) else 0.
    for k in K: V[k] = np.array([best(q[k], AR(q["labels"][0])) for q, _ in Q])
    for k in ("half", "basic"): V[k] = np.array([best(c[k], AR(q["labels"][0])) for q, c in Q])
    print(t, len(Q))
    for k, v in V.items(): e = V[last] - v; m = np.array([e[who == w].mean() for w in np.unique(who)]); print(f"  {k:8s} {v.mean():.1f} | method minus this by person {m.mean():+.1f} {np.percentile(m[rng.integers(0, len(m), (4000, len(m)))].mean(1), [2.5, 97.5]).round(1)}")
    if last == "routed": e = V["routed"] - V["two"]; print("  routed minus two is the line 'two' above")
