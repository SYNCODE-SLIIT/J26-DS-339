"""Recompute, from saved results only, the numbers used in the paper for singing and the chooser."""
import sys; from pathlib import Path
R0 = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R0 / "tools"), str(R0 / "src")]; sys.argv = ["x", "none"]
from version2 import *
from better_search import held
J = lambda d, g: {p.name: json.loads(p.read_text()) for p in sorted((R / "results" / d).glob(g))}
F = lambda N, q: float(np.mean([f1(whole(AR(N)), whole(AR(l))) for l in q["labels"]]))
for d in ("version2", "version22", "version23", "version24"):
    A = J(d, "sung_*.json"); print("\n", d, len(A), [k for k in next(iter(A.values())) if k not in ("labels",)])
    for k in ("before", "ours", "two", "chosen", "three", "new", "routed", "by_game", "inside", "game"):
        Q = [q for q in A.values() if isinstance(q.get(k), list) and q[k]]
        if Q: h = [F(q[k], q) for q in Q if held(q["name"])]; print(f"   {k:8s} all {np.mean([F(q[k], q) for q in Q]):.1f} ({len(Q)}) new {np.mean(h):.1f} ({len(h)})")
