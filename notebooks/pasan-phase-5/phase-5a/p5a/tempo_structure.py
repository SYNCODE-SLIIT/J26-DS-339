"""Structured version that follows the tempo: changing chord is encouraged in slow songs and costs more in fast ones. No training.
python -m p5a.tempo_structure tune      settings on validation (singing only), with a version that ignores tempo as control
python -m p5a.tempo_structure score     validation and test once, writes runs/auto/R06/tempo_structure.json

Cost of any chord change = a + b * log2(tempo / 110). b = 0 ignores the tempo.
Rule, fixed before tuning: at most 0.5 points of exact accuracy below the structured version, no more changes on beat 3 and no more bars that
repeat the same two chords than real songs; then the smallest average gap to the real changes per bar over the five tempo groups."""
import itertools
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .auto import AUTO
from .config import RUNS
from .structure import SCFG, bars, init, similar, stat, structured, table
from .suggest import load, moves
from .tempo_check import EDGES, NAMES

# Second grid: the first one (mid up to 1) let only 7 of 128 settings through the rule, because encouraged changes landed on beat 3.
GRID = [(.7, .15, lam, mid, .6, a, b) for lam, mid, a, b in itertools.product((0, .25, .5), (1, 1.5, 2.5), (-.25, -.5, -.75, -1, -1.5), (0, .25, .5, .75, 1))]


def cost(bpm, a, b):
    return a + b * float(np.log2(np.clip(bpm, 50, 200) / 110))


def measure(p, e, D, B):
    r, y, m = stat(p, e, D, B), e["y"], e["eval"]
    ok = m[1:] & m[:-1]
    c, t = (p[1:] != p[:-1]) & ok, (y[1:] != y[:-1]) & ok
    return dict(r, pairs=float(ok.sum()), same=float((c & t).sum()), mine=float(c.sum()), true=float(t.sum()))


def job(a):
    q, e, bpm, other, G = a
    B = bars(e["pos"])
    D = similar(e["X"], B)
    f = lambda g, t: structured(q, e["X"], e["pos"], *g[:5], cost(t, *g[5:]), D)
    return [measure(p, e, D, B) for p in (q.argmax(1), np.where(e["y"] < 0, 0, e["y"]))] + [measure(f(g, bpm), e, D, B) for g in G] + [measure(f(g, other), e, D, B) for g in G[-1:]]


def run(t, G):
    """Rows: safe, real, one per setting, and the last setting with the tempo of another song."""
    S, (Q, E) = pickle.loads((AUTO / "songs.pkl").read_bytes()), load(t, True)
    bpm = np.array([float(S[e["id"]]["stats"]["bpm"]) for e in E])
    mix = bpm[np.random.default_rng(0).permutation(len(bpm))]
    with ProcessPoolExecutor(12, initializer=init, initargs=(moves(),)) as ex:
        return list(zip(*ex.map(job, [(q, e, b, o, G) for q, e, b, o in zip(Q, E, bpm, mix)], chunksize=2))), np.digitize(bpm, EDGES) - 1


def rates(R, k):
    return [4 * sum(r["mine"] for r, i in zip(R, k) if i == g) / sum(r["pairs"] for r, i in zip(R, k) if i == g) for g in range(5)]


def row(R, k, real, base=None):
    o, v = table(R, base), rates(R, k)
    o["changes_per_bar_by_tempo"] = {n: round(x, 2) for n, x in zip(NAMES, v)}
    o["gap_to_real"] = round(float(np.mean(np.abs(np.array(v) - real))), 3)
    o["change_f1"] = round(200 * sum(r["same"] for r in R) / sum(r["mine"] + r["true"] for r in R), 1)
    return o


if __name__ == "__main__":
    C = json.loads(SCFG.read_text())
    old = (*C["structured"], 0, 0)
    if sys.argv[1] == "tune":
        R, k = run("val", [old] + GRID)
        real = np.array(rates(R[1], k))
        safe, true = row(R[0], k, real), row(R[1], k, real)
        T = [row(r, k, real, R[2]) for r in R[2:-1]]  # differences are against the structured version
        for n, o in (("safe", safe), ("real", true), ("structured", T[0])):
            print(n, o)
        ok = [i for i in range(1, len(T)) if T[i]["exact"] >= T[0]["exact"] - .5 and T[i]["bars_changing_on_beat_3"] <= true["bars_changing_on_beat_3"]
              and T[i]["same_two_chords_as_bar_before"] <= true["same_two_chords_as_bar_before"]]
        pick = {}
        for n, I in (("tempo_aware", [i for i in ok if GRID[i - 1][6]]), ("more_changes_no_tempo", [i for i in ok if not GRID[i - 1][6]])):
            I = sorted(I, key=lambda i: T[i]["gap_to_real"])
            print(f"\n{n}: {len(I)} allowed settings (th, tau, lam, mid, cap, a, b)")
            for i in I[:3]:
                print(GRID[i - 1], T[i])
            if I:
                pick[n] = GRID[I[0] - 1]
        SCFG.write_text(json.dumps({**{k: C[k] for k in ("structured", "most_exact")}, **pick}))
    else:
        out = dict(settings={k: C[k] for k in ("structured", "more_changes_no_tempo", "tempo_aware")})
        for t in ("val", "test"):
            R, k = run(t, [old, C["more_changes_no_tempo"], C["tempo_aware"]])
            real = np.array(rates(R[1], k))
            out[t] = {n: row(r, k, real, R[2]) for n, r in zip(("safe", "real", "structured", "more_changes_no_tempo", "tempo_aware", "tempo of another song"), R)}
            for n, o in out[t].items():
                print(t, n, o)
        (RUNS / "auto/R06/tempo_structure.json").write_text(json.dumps(out, indent=1))
