"""Make common chords less likely when predicting. No training: works on saved, seed-averaged probabilities.

python -m p5a.balance RUN [MODEL...]     models are averaged; default J_ft BiLSTM

freq: divide each chord's probability by its frequency in the training labels to the power s.
song: divide by the average probability the model gives that chord over the whole song, to the power s.
The strength is chosen on validation. The honest validation gain comes from choosing it on one half of the songs and
scoring the other half, over 20 random splits. Test is only reported.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .auto import AUTO, GROUP, credit_table, evals
from .config import ROOT, RUNS
from .metrics import bootstrap

GRID = [0, .05, .1, .15, .2, .3, .4, .5, .7, 1.0]
G, CREDIT = GROUP.numpy(), credit_table()
FREQ = np.maximum(np.array(json.loads((ROOT / "auto_chord_freq.json").read_text())), 1e-5)


def adjust(q, how, s):
    """q: beats x 84 probabilities of one song."""
    prior = FREQ if how == "freq" else np.maximum(q.mean(0), 1e-5)
    z = np.log(q + 1e-12) - s * np.log(prior)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def stats(q, e):
    m, y = e["eval"], e["y"]
    p = q.argmax(1)
    top = np.argsort(-q[m], 1)[:, :3]
    yy, pp = y[m], p[m]
    both = m[1:] & m[:-1]
    ct, cp = (y[1:] != y[:-1])[both], (p[1:] != p[:-1])[both]
    r = dict(n=m.sum(), hit=(pp == yy).sum(), top3=(top == yy[:, None]).any(1).sum(), func=(G[pp] == G[yy]).sum(),
             root=(pp // 7 == yy // 7).sum(), credit=CREDIT[yy, pp].sum(), uniq=len(np.unique(pp)), uniq_true=len(np.unique(yy)),
             one=np.bincount(pp).max() / m.sum() > .5, one_true=np.bincount(yy).max() / m.sum() > .5,
             tp=(ct & cp).sum(), np_=cp.sum(), nt=ct.sum())
    for k, n in enumerate(("T", "PD", "D")):
        r["r" + n], r["n" + n] = ((G[yy] == k) & (G[pp] == k)).sum(), (G[yy] == k).sum()
    return {k: float(v) for k, v in r.items()}


def total(S):
    t = {k: sum(s[k] for s in S) for k in S[0]}
    r = {k: round(100 * t[k] / t["n"], 2) for k in ("hit", "top3", "func", "root", "credit")}
    r |= {f"recall_{k}": round(100 * t["r" + k] / t["n" + k], 1) for k in ("T", "PD", "D")}
    r |= {k: round(t[k] / len(S), 3) for k in ("uniq", "uniq_true", "one", "one_true")}
    r["change_f1"] = round(200 * t["tp"] / max(t["np_"] + t["nt"], 1), 1)
    return r


def job(a):
    q, e, how, s = a
    return stats(adjust(q, how, s) if s else q, e)


def main(run, names):
    E, P = evals(), [pickle.loads((AUTO / run / f"avg_{n}.pkl").read_bytes()) for n in names]
    Q = {t: [sum(z) / len(P) for z in zip(*[p[t] for p in P])] for t in ("val", "test")}
    A = {}
    with ProcessPoolExecutor(3) as ex:
        for t in Q:
            for how in ("freq", "song"):
                for s in GRID:
                    A[t, how, s] = list(ex.map(job, [(q, e, how, s) for q, e in zip(Q[t], E[t])], chunksize=32))
    acc = lambda S, I=None: sum(S[i]["hit"] for i in (range(len(S)) if I is None else I)) / sum(S[i]["n"] for i in (range(len(S)) if I is None else I))
    out = dict(run=run, models=names)
    for how in ("freq", "song"):
        best = max(GRID, key=lambda s: acc(A["val", how, s]))
        rng, n, gain = np.random.default_rng(0), len(Q["val"]), []
        for _ in range(20):
            I = rng.permutation(n)
            for a, b in ((I[:n // 2], I[n // 2:]), (I[n // 2:], I[:n // 2])):
                s = max(GRID, key=lambda s: acc(A["val", how, s], a))
                gain.append(acc(A["val", how, s], b) - acc(A["val", how, 0], b))
        out[how] = dict(best=best, held_out_val_gain=round(100 * float(np.mean(gain)), 3),
                        table={t: {s: total(A[t, how, s]) for s in GRID} for t in Q}, diff={})
        for t in Q:
            print(f"== {how} {t}")
            for s in GRID:
                print(s, out[how]["table"][t][s])
                lo, hi = bootstrap([dict(hit=x["hit"], n=x["n"]) for x in A[t, how, s]], [dict(hit=x["hit"], n=x["n"]) for x in A[t, how, 0]])
                out[how]["diff"][f"{t}|{s}"] = [round(100 * float(v), 2) for v in (acc(A[t, how, s]) - acc(A[t, how, 0]), lo, hi)]
            print("exact accuracy change (95%):", {s: out[how]["diff"][f"{t}|{s}"] for s in GRID[1:]})
        print(how, "best on validation:", best, "| gain on held-out validation songs:", out[how]["held_out_val_gain"])
    (RUNS / f"auto/{run}/balance_{'+'.join(names)}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["J_ft", "BiLSTM"])
