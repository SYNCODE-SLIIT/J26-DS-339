"""Theory test: do learned function progressions (T -> PD -> D -> T, by beat of the bar) improve function prediction?
Transitions come from human-annotated Hooktheory training songs. Uses the saved R02 mix, trains no network.

python -m p5a.function_flow
"""
import json

import numpy as np

from .auto import STORE, corpus, evals
from .config import RUNS
from .function_check import THEORY, probs, show, stats


def learn():
    """log P(next function | function, does the next beat start a bar), plus the function shares."""
    z = np.load(STORE / "index.npz")
    y, pos = np.load(STORE / "y.npy", mmap_mode="r"), np.load(STORE / "pos.npy", mmap_mode="r")
    A, n = np.ones((2, 4, 4)), np.ones(4)
    for i in np.flatnonzero(z["source"] == 1):
        a, b = z["off"][i], z["off"][i + 1]
        v, p = np.asarray(y[a:b]), np.asarray(pos[a:b])
        f = THEORY[v.clip(0)]
        ok = (v[1:] >= 0) & (v[:-1] >= 0)
        np.add.at(A, ((p[1:] == 0)[ok].astype(int), f[:-1][ok], f[1:][ok]), 1)
        n += np.bincount(f[v >= 0], minlength=4)
    return A / A.sum(2, keepdims=True), n / n.sum()


def viterbi(e, pos, L):
    s, back = e[0].copy(), np.zeros((len(e), 4), int)
    for t in range(1, len(e)):
        m = s[:, None] + L[int(pos[t] == 0)]
        back[t] = m.argmax(0)
        s = m.max(0) + e[t]
    path = [int(s.argmax())]
    for t in range(len(e) - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])


def main():
    A, prior = learn()
    move = A[1] * (1 - np.eye(4))
    print("Where human songs go when the function changes at a bar line (rows from, columns to: T PD D other)")
    print((move / move.sum(1, keepdims=True)).round(2))
    G, E, out = np.eye(4)[THEORY], evals(), {}
    for split in ("val", "test"):
        c = corpus(E[split])
        F = [p @ G for p in probs("R02", ["J_ft", "BiLSTM"], c)]
        Y = [THEORY[s["y"].clip(0)] for s in c.songs]
        m = np.concatenate([s["eval"] for s in c.songs])
        rec = lambda Q: [round(float((np.concatenate(Q)[m] == k)[np.concatenate(Y)[m] == k].mean()), 3) for k in range(3)]
        print("==", split, "| always tonic", round(float((np.concatenate(Y)[m] == 0).mean()), 4))
        q0 = [f.argmax(1) for f in F]
        ref = stats(c, [q == t for q, t in zip(q0, Y)])
        r = out[split] = {"plain": dict(show("no progression", ref), recall=rec(q0))}
        for w in (0.05, 0.1, 0.2, 0.4):
            for name, L in (("progression", np.log(A)), ("stay_or_move_only", None)):
                if L is None:  # control: same chance of staying, but no preference about where to go
                    st = A[:, range(4), range(4)]
                    L = np.log(np.where(np.eye(4, dtype=bool)[None], st[:, :, None], (1 - st[:, :, None]) / 3))
                q = [viterbi(np.log(f + 1e-9), s["pos"], w * L) for f, s in zip(F, c.songs)]
                r[f"{name}@{w}"] = dict(show(f"{name}, strength {w}", stats(c, [a == t for a, t in zip(q, Y)]), ref), recall=rec(q))
    (RUNS / "auto/function_flow.json").write_text(json.dumps(out, indent=1))
    print({s: {k: v["recall"] for k, v in r.items()} for s, r in out.items()})


if __name__ == "__main__":
    main()
