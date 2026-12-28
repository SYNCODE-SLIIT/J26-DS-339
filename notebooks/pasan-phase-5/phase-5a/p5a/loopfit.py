"""Alternatives as repeating four-bar loops, one chord per bar, fitted to the models' probabilities over all repeats.
python -m p5a.loopfit val|test [voice]    settings are chosen on validation (normal key); needs val to run first"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .balance import FREQ
from .config import ROOT, RUNS
from .metrics import bootstrap
from .suggest import CFG, load, loops, measure, moves, path, suggest
from . import suggest as sg

LCFG = ROOT / "auto_loopfit.json"
CAND = 10


def fit_loop(q, pos, span, tau, lam, W, avoid=(), least=1):
    """Best loop c1 c2 c3 c4 (neighbours differ) for every `span` bars; loops in `avoid` must differ in at least two bars."""
    s, bar = np.log(q + 1e-9) - tau * np.log(FREQ), np.maximum(np.cumsum(pos == 0) - 1, 0)
    out, picked = np.zeros(len(q), int), []
    n = int(bar.max()) + 1
    cuts = [(a, min(a + span, n)) for a in range(0, n, span)]
    if len(cuts) > 1 and cuts[-1][1] - cuts[-1][0] < 4:  # a short tail joins the section before it
        cuts[-2:] = [(cuts[-2][0], n)]
    for k, (a, b) in enumerate(cuts):
        i = (bar >= a) & (bar < b)
        g = np.stack([s[i & (bar % 4 == j)].sum(0) if (i & (bar % 4 == j)).any() else np.zeros(84) for j in range(4)])
        C = np.argsort(-g.max(0) - g.sum(0))[:CAND]
        L = np.array([c for c in itertools.product(C, repeat=4) if all(c[j] != c[(j + 1) % 4] for j in range(4))])
        v = g[np.arange(4), L].sum(1) / i.sum() + lam * W[L, np.roll(L, -1, 1)].mean(1) / 4
        v = np.where([len(set(c)) >= least for c in L.tolist()], v, -np.inf)
        for o in avoid:
            v = np.where((L != o[k]).sum(1) >= 2, v, -np.inf)
        best = L[v.argmax()]
        picked.append(best)
        out[i] = best[bar[i] % 4]
    return out, picked


def three(q, pos, span, tau, lam, W, least=3):
    """Safe version, best loop, and the best other loop with at least `least` different chords."""
    a, la = fit_loop(q, pos, span, tau, lam, W)
    b, _ = fit_loop(q, pos, span, tau, lam, W, [la], least)
    return [q.argmax(1), a, b]


GRID = list(itertools.product((8, 16, 10 ** 6), (0, .3, .5), (0, .3)))
B8 = lambda P, e: sum(np.array([((p == e["y"]) & e["eval"])[np.cumsum(e["pos"] == 0) // 8 == i].sum() for p in P]).max() for i in np.unique(np.cumsum(e["pos"] == 0) // 8))


def _tune(a):
    q, e, W = a
    y, m = e["y"], e["eval"]
    r = [three(q, e["pos"], *g, W, 1) for g in GRID]
    return [[max((p == y)[m].sum() for p in P), (P[1] == y)[m].sum(), m.sum()] for P in r]


def _score(a):
    q, e, W, g, c, k = a
    sg.W = W
    s = q.argmax(1)
    f, u = three(q, e["pos"], *g, W), suggest(q, e["pos"], *c)
    C = {"fitted loops": f, "fitted loops, any number of chords": three(q, e["pos"], *g, W, 1), "earlier alternatives": u, "loop + earlier alternative": [s, f[1], u[1]], "pop loops": [s] + loops(e),
         "loops fitted to misplaced melody": [s] + three(np.roll(q, k * 4 + 2, 0), e["pos"], *g, W)[1:]}
    return {n: dict(measure(P, e), b8=float(B8(P, e))) for n, P in C.items()}


if __name__ == "__main__":
    t, voice = sys.argv[1], len(sys.argv) > 2
    (Q, E), W = load(t, voice), moves()
    with ProcessPoolExecutor(6) as ex:
        if t == "val" and not voice:
            R = np.array(list(ex.map(_tune, [(q, e, W) for q, e in zip(Q, E)], chunksize=4)), float)
            a = 100 * R[:, :, :2].sum(0) / R[:, :, 2:].sum(0)
            for i in np.argsort(-a[:, 0])[:5]:
                print("span, tau, lam =", GRID[i], "best of 3", round(a[i, 0], 2), "| loop alone", round(a[i, 1], 2))
            LCFG.write_text(json.dumps(GRID[int(a[:, 0].argmax())]))
        g, c = json.loads(LCFG.read_text()), tuple(json.loads(CFG.read_text())[k] for k in "dlm")
        R = list(ex.map(_score, [(q, e, W, g, c, 3 + i % 11) for i, (q, e) in enumerate(zip(Q, E))], chunksize=4))
    tot, out = lambda S, k: sum(s[k] for s in S), {}
    for n in R[0]:
        S = [r[n] for r in R]
        f = lambda a, b="n": round(100 * tot(S, a) / tot(S, b), 1)
        out[n] = dict(per_song=f("best"), per_8_bars=f("b8"), each=[f(f"hit{i}") for i in range(3)], melody=[f(f"fit{i}", "mel") for i in range(3)], one_chord=[f(f"one{i}", "k") for i in range(3)],
                      chords=[round(tot(S, f"uniq{i}") / len(S), 1) for i in range(3)], order_best=round(tot(S, "ordb") / len(S), 1),
                      loops_minus_this={k: [round(100 * float(v), 1) for v in bootstrap([r["fitted loops"] for r in R], S, key=(k, "n"))] for k in ("best", "b8")})
        print(t, "voice" if voice else "", n, out[n])
    (RUNS / f"auto/R06/loopfit_{t}{'_voice' if voice else ''}.json").write_text(json.dumps(out, indent=1))
