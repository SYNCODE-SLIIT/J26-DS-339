"""Three complete progressions per song from the saved models. No training.
python -m p5a.suggest tune          chooses the settings on validation (normal key), writes auto_suggest.json
python -m p5a.suggest score val|test [voice]    compares with controls; `voice` = key found from the singing alone

1 safe    the normal prediction (most likely chord per beat)
2, 3 alternatives   best path through the probabilities (common chords slightly less likely) that pays `d` for every beat on which
          it repeats an earlier suggestion, `m` for a chord change away from beat 1, and gets `l` * the Hooktheory move score
"""
import itertools
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .auto import AUTO, ROOT, evals
from .balance import FREQ
from .config import RUNS
from .metrics import bootstrap
from .sequence import moves
from .theory_check import CT, collapse, lcs, runs

CFG = ROOT / "auto_suggest.json"
W = None


def init(w):
    global W
    W = w


def path(s, pos, l, m):
    v, back, stay = s[0], [], np.eye(84, dtype=bool)
    move, off = l * W, np.where(stay, 0, m)
    for t in range(1, len(s)):
        a = v[:, None] + move - (off if pos[t] else 0)
        i = a.argmax(0)
        back.append(i)
        v = a[i, np.arange(84)] + s[t]
    x = [v.argmax()]
    for i in back[::-1]:
        x.append(i[x[-1]])
    return np.array(x[::-1])


def suggest(q, pos, d, l, m, n=3):
    out = [q.argmax(1)]
    s = np.log(q + 1e-9) - 0.3 * np.log(FREQ)
    for _ in range(n - 1):
        used = np.zeros_like(s)
        for p in out:
            used[np.arange(len(p)), p] = d  # a chord is not punished twice when both earlier ones share it
        out.append(path(s - used, pos, l, m))
    return out


def loops(e):
    """Two famous four-bar loops, one chord per bar: I V vi IV and vi IV I V."""
    bar = np.cumsum(e["pos"] == 0)
    return [np.array(c)[bar % 4] for c in ([0, 49, 64, 35], [64, 35, 0, 49])]


def measure(P, e):
    y, m = e["y"], e["eval"]
    pcp = e["X"][:, 60:72][m]
    r = dict(n=m.sum(), mel=pcp.sum(), k=1.)
    hit = [(p == y)[m].sum() for p in P]
    r["safe"], r["best"], r["win"] = hit[0], max(hit), float(np.argmax(hit) > 0)
    r["any"] = np.any([(p == y)[m] for p in P], 0).sum()
    for i, p in enumerate(P):
        r[f"hit{i}"], r[f"fit{i}"] = hit[i], (pcp * CT[p[m]]).sum()
        r[f"uniq{i}"], r[f"one{i}"] = len(np.unique(p[m])), float(np.bincount(p[m]).max() / m.sum() > .5)
        r[f"same{i}"] = (p == P[0])[m].sum()
    r["ch_n"] = sum((y[a + 1:b] != y[a:b - 1]).sum() for a, b in runs(m))
    f, w = [], 0
    for i, p in enumerate(P):
        r[f"ch{i}"] = sum((p[a + 1:b] != p[a:b - 1]).sum() for a, b in runs(m))
        L = [(lcs(x, z), len(x) + len(z)) for a, b in runs(m) for x, z in [(collapse(p[a:b]), collapse(y[a:b]))]]
        f.append(200 * sum(a for a, _ in L) / max(sum(b for _, b in L), 1))
    r["ord0"], r["ordb"] = f[0], max(f)
    return {k: float(v) for k, v in r.items()}


def _tune(a):
    q, e, G = a
    y, m = e["y"], e["eval"]
    return [max((p == y)[m].sum() for p in suggest(q, e["pos"], *c)) for c in G] + [(q.argmax(1) == y)[m].sum(), m.sum()]


def _job(a):
    q, e, c, other, seed = a
    s = suggest(q, e["pos"], *c)
    k = int(np.random.default_rng(seed).integers(8, max(9, len(q) - 8)))
    rank = np.argsort(-q, 1)
    C = {"ours": s, "2nd and 3rd best chord per beat": [s[0], rank[:, 1], rank[:, 2]], "pop loops": [s[0]] + loops(e),
         "alternatives moved": [s[0]] + [np.roll(p, k) for p in s[1:]],
         "alternatives of another song": [s[0]] + [np.resize(p, len(q)) for p in suggest(*other, *c)[1:]]}
    return {n: measure(P, e) for n, P in C.items()}


def load(t, voice=False):
    if voice:
        return pickle.loads((AUTO / f"R06/voice_{t}.pkl").read_bytes()), evals()[t + "_melkey"]
    A = [pickle.loads((AUTO / f"R06/avg_{n}.pkl").read_bytes())[t] for n in ("J_long", "BiLSTM")]
    return [(a + b) / 2 for a, b in zip(*A)], evals()[t]


def tune():
    Q, E = load("val")
    G = list(itertools.product((.5, 1, 2, 4), (0, .2), (0, .5, 1, 2)))
    with ProcessPoolExecutor(8, initializer=init, initargs=(moves(),)) as ex:
        R = np.array(list(ex.map(_tune, [(q, e, G) for q, e in zip(Q, E)], chunksize=4)), float)
    acc = lambda I: 100 * R[I].sum(0)[:-1] / R[I, -1].sum()
    a = acc(np.arange(len(R)))
    b = int(a[:-1].argmax())
    for i in np.argsort(-a[:-1])[:6]:
        print("d, l, m =", G[i], "best of 3:", round(a[i], 2))
    rng, held = np.random.default_rng(0), []
    for _ in range(20):
        I = rng.permutation(len(R))
        for x, z in ((I[::2], I[1::2]), (I[1::2], I[::2])):
            v = acc(z)
            held.append(v[acc(x)[:-1].argmax()] - v[-1])
    print("safe alone", round(a[-1], 2), "| chosen", G[b], round(a[b], 2), "| gain on held-out halves", round(float(np.mean(held)), 2))
    CFG.write_text(json.dumps(dict(d=G[b][0], l=G[b][1], m=G[b][2])))


def score(t, voice):
    Q, E = load(t, voice)
    c = tuple(json.loads(CFG.read_text())[k] for k in "dlm")
    n, k = len(E), 37
    with ProcessPoolExecutor(5, initializer=init, initargs=(moves(),)) as ex:
        R = list(ex.map(_job, [(Q[i], E[i], c, (Q[(i + k) % n], E[(i + k) % n]["pos"]), i) for i in range(n)], chunksize=4))
    g, out = lambda S, k: sum(s[k] for s in S), {}
    for name in R[0]:
        S = [r[name] for r in R]
        f = lambda a, b="n": round(100 * g(S, a) / g(S, b), 1)
        out[name] = o = dict(safe=f("safe"), best_of_3=f("best"), any_per_beat=f("any"), alternative_wins=f("win", "k"), order_safe=round(g(S, "ord0") / n, 1), order_best=round(g(S, "ordb") / n, 1),
                             each=[f(f"hit{i}") for i in range(3)], melody=[f(f"fit{i}", "mel") for i in range(3)], chords=[round(g(S, f"uniq{i}") / n, 1) for i in range(3)],
                             one_chord=[f(f"one{i}", "k") for i in range(3)], changes=[round(g(S, f"ch{i}") / g(S, "ch_n"), 2) for i in range(3)], same_as_safe=[f(f"same{i}") for i in range(3)])
        o["ours_minus_this"] = [round(100 * float(v), 1) for v in bootstrap([r["ours"] for r in R], S, key=("best", "n"))]
        print(t, "voice" if voice else "", name, o)
    (RUNS / f"auto/R06/suggest_{t}{'_voice' if voice else ''}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    tune() if sys.argv[1] == "tune" else score(sys.argv[2], len(sys.argv) > 3)
