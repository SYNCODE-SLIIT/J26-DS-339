"""Fairer order control for theory_check: shuffle the predicted chords without putting equal chords side by side."""
import sys
import numpy as np
from .theory_check import *

def shuffle(s, rng):
    """Random swaps that never create a repeat, so the shuffled sequence stays as long as the real one."""
    s = s.copy()
    ok = lambda i: (i == 0 or s[i] != s[i - 1]) and (i == len(s) - 1 or s[i] != s[i + 1])
    for _ in range(20 * len(s)):
        i, j = rng.integers(len(s), size=2)
        s[i], s[j] = s[j], s[i]
        if not (ok(i) and ok(j)):
            s[i], s[j] = s[j], s[i]
    return s

if __name__ == "__main__":
    t = sys.argv[1]
    a = lambda *x: np.array(x)
    assert warp(a(0,0,1,1), a(0,1,1,1), 0) == 3 and warp(a(0,0,1,1), a(0,1,1,1), 1) == 4   # one beat late: fixed by stretching
    assert warp(a(1,0), a(0,1), 1) == 1 and lcs(a(0,5,7,0), a(0,7,0)) == 3                # order can't be swapped
    E, rng = evals()[t], np.random.default_rng(0)
    A = [pickle.loads((AUTO / f"R06/avg_{n}.pkl").read_bytes())[t] for n in ("J_long", "BiLSTM")]
    S = []
    for q1, q2, e in zip(*A, E):
        p, r = (q1 + q2).argmax(1), dict(real=0., shuf=0., d=0., n=0.)
        for i, j in runs(e["eval"]):
            x, y = collapse(p[i:j]), collapse(e["y"][i:j])
            r["real"] += 2 * lcs(x, y); r["shuf"] += 2 * np.mean([lcs(shuffle(x, rng), y) for _ in range(5)]); r["n"] += len(x) + len(y)
        r["d"] = r["real"] - r["shuf"]; S.append(r)
    print(t, "order F1", round(100*g(S,"real")/g(S,"n"),1), "| same chords, fair shuffle", round(100*g(S,"shuf")/g(S,"n"),1), "| difference", np.round(100*bootstrap(S,key=("d","n")),1))
