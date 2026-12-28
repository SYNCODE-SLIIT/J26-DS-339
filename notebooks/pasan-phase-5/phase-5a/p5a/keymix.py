"""Melody-only key: try several keys and combine the answers. No training.  python -m p5a.keymix RUN MODEL...

Each frame shift k moves melody and chords by k semitones; answers are moved back before they are combined, so the score
is still "exact chord". Key weights: exp(a * melody key score + b * the model's own confidence in that key).
a and b are chosen on validation; test is only reported.
"""
import json
import pickle
import sys

import numpy as np
import torch

from .auto import AUTO, CKPT, MODELS, SPLIT, corpus, evals, make
from .config import RUNS
from .keys import KeyModel
from .metrics import bootstrap
from .sources import load_hooktheory, norm
from .train import DEV, predict

SHIFTS = [0, 5, 7, 2, 10, 3, 9]


def key_scores():
    """Melody-only log-score of each key per song, from the same key model as `build`."""
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    sp = json.loads(SPLIT.read_text())
    held = [S[i] for i in sp["test"] + sp["val"] if i in S]
    ha, ht = {norm(s["artist"]) for s in held}, {norm(s["title"]) for s in held}
    km = KeyModel([h for h in load_hooktheory() if norm(h["artist"]) not in ha and norm(h["title"]) not in ht])
    return {s["id"]: km.bar_scores(s, use_chords=False)[0].sum(0) for s in held}


def rolled(P, k):
    """Songs with melody and chords moved up by k semitones."""
    out = []
    for p in P:
        X = p["X"].copy()
        for o in (0, 15, 30, 45, 60):
            X[:, o:o + 12] = np.roll(X[:, o:o + 12], k, 1)
        out.append(dict(p, X=X, y=np.where(p["y"] >= 0, (p["y"] + 7 * k) % 84, p["y"])))
    return out


def frames(run, names, P):
    """Seed- and model-averaged probabilities per shift, moved back to the original frame."""
    Q = {}
    for k in SHIFTS:
        R = rolled(P, k)
        tot = None
        for n in names:
            c = corpus(R, MODELS[n].get("L", 64))
            fs = sorted((CKPT / f"auto/{run}").glob(f"{n}@s[0-9].pt"))
            for f in fs:
                m = make(n)
                m.load_state_dict(torch.load(f, weights_only=False, map_location=DEV)["model"])
                q = [np.exp(l) / len(fs) / len(names) for _, l in predict(m, c)]
                tot = q if tot is None else [a + b for a, b in zip(tot, q)]
        Q[k] = [np.roll(q, -7 * k, 1) for q in tot]
    return Q


def combine(Q, K, P, a, b):
    out = []
    for i, p in enumerate(P):
        best = int(np.argmax(K[p["id"]]))
        s = np.array([a * (K[p["id"]][(best - k) % 12] - K[p["id"]][best]) + b * np.log(Q[k][i].max(1) + 1e-9).sum() for k in SHIFTS])
        w = np.exp(s - s.max())
        out.append(sum(x * Q[k][i] for x, k in zip(w / w.sum(), SHIFTS)))
    return out


def hits(q, P):
    return [dict(hit=float((x.argmax(1) == p["y"])[p["eval"]].sum()), n=float(p["eval"].sum())) for x, p in zip(q, P)]


acc = lambda S: 100 * sum(s["hit"] for s in S) / sum(s["n"] for s in S)

if __name__ == "__main__":
    run, names = sys.argv[1], sys.argv[2:]
    E, K = evals(), key_scores()
    Q = {t: frames(run, names, E[t]) for t in ("val_melkey", "test_melkey")}
    V, T = E["val_melkey"], E["test_melkey"]
    grid = [(a, b) for a in (.02, .05, .1, .2, .5, 1) for b in (0, .02, .05, .1, .2, .5, 1)]
    H = {ab: hits(combine(Q["val_melkey"], K, V, *ab), V) for ab in grid}
    best = max(grid, key=lambda ab: acc(H[ab]))
    print("top settings", [(ab, round(acc(H[ab]), 2)) for ab in sorted(grid, key=lambda ab: -acc(H[ab]))[:5]])
    rng, gain = np.random.default_rng(0), []
    B = hits(Q["val_melkey"][0], V)
    for _ in range(20):
        I = rng.permutation(len(V))
        for a, b in ((I[::2], I[1::2]), (I[1::2], I[::2])):
            ab = max(grid, key=lambda ab: acc([H[ab][i] for i in a]))
            gain.append(acc([H[ab][i] for i in b]) - acc([B[i] for i in b]))
    out = dict(best=best, held_out_val_gain=round(float(np.mean(gain)), 2))
    for t, P in (("val_melkey", V), ("test_melkey", T)):
        a, b = hits(combine(Q[t], K, P, *best), P), hits(Q[t][0], P)
        out[t] = dict(before=round(acc(b), 2), after=round(acc(a), 2), diff=[round(100 * float(v), 2) for v in bootstrap(a, b)])
    print(run, names, out)
    (RUNS / f"auto/{run}/keymix_{'+'.join(names)}.json").write_text(json.dumps(out, indent=1))
