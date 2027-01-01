"""Structured version of the safe prediction: repeated bars share chords, chords change on beats 1 and 3 only, less sitting on one chord.
No training. Idea from Pasan's listening test (30 Dec 2026).
python -m p5a.structure tune      settings on validation, key found from the singing alone; writes auto_structure.json
python -m p5a.structure score     validation and test with those settings; writes runs/auto/R06/structure.json

1 repeats   4/4 bars whose melody matches (best aligned four-bar window, cosine >= th) add up their log-probabilities
            (bars less than four apart never share, so a phrase cannot shrink to one repeated bar)
2 path      best path over half bars; common chords count less (tau), Hooktheory moves count lam, a change on beat 3 costs mid
3 cap       if one chord covers more than `cap` of the song, it is made less likely until it does not
4 copy      each group of repeated bars gets the member's bar that suits the whole group best
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import suggest as sg
from .balance import FREQ
from .config import ROOT, RUNS
from .metrics import bootstrap
from .suggest import load, moves
from .theory_check import CT

SCFG = ROOT / "auto_structure.json"
K = 4  # bars per compared window
GRID = list(itertools.product((.7, .8), (0, .15, .3), (0, .25, .5), (.5, 1, 2), (1, .6)))  # th, tau, lam, mid, cap


def bars(pos):
    """First beats of the bars that have four beats."""
    b = np.flatnonzero(pos == 0)
    return b[np.diff(np.append(b, len(pos))) == 4]


def similar(X, B):
    """Melody similarity of each pair of bars: the best four-bar window pair that contains them at the same place."""
    N, D = len(B), np.zeros((len(B), len(B)))
    if N < 2 * K:
        return D
    F = np.stack([X[a:a + 4, 60:72].ravel() for a in B]).astype(float)
    n = np.linalg.norm(F, axis=1)
    S = F @ F.T / np.maximum(n[:, None] * n, 1e-9)
    M = sum(S[t:N - K + 1 + t, t:N - K + 1 + t] for t in range(K)) / K
    i = np.arange(len(M))
    M[abs(i[:, None] - i) < K] = 0
    for t in range(K):
        D[t:t + len(M), t:t + len(M)] = np.maximum(D[t:t + len(M), t:t + len(M)], M)
    return D


def groups(D, th):
    """Groups of repeated bars. Two groups join only if their average similarity reaches th and no two of their bars are closer than K."""
    G = [[i] for i in range(len(D))]
    A = D.copy()
    i = np.arange(len(D))
    A[abs(i[:, None] - i) < K] = -np.inf
    n = np.ones(len(D))
    while len(D) and A.max() >= th:
        i, j = np.unravel_index(A.argmax(), A.shape)
        A[i] = A[:, i] = (n[i] * A[i] + n[j] * A[j]) / (n[i] + n[j])
        A[j] = A[:, j] = A[i, i] = -np.inf
        n[i] += n[j]
        G[i] += G[j]
        G[j] = []
    return [g for g in G if len(g) > 1]


def route(h, first, lam, mid, turn):
    """Best path over half bars. Any chord change costs `turn` (negative = encouraged, but only for a new root,
    or E and Em would take turns), one on beat 3 costs `mid` more."""
    root = np.arange(84) // 7
    move = lam * sg.W - np.where(root[:, None] == root, max(turn, 0), turn) * ~np.eye(84, dtype=bool)
    late = mid * ~np.eye(84, dtype=bool)
    v, back = h[0], []
    for t in range(1, len(h)):
        a = v[:, None] + (move if first[t] else move - late)
        i = a.argmax(0)
        back.append(i)
        v = a[i, np.arange(84)] + h[t]
    x = [v.argmax()]
    for i in back[::-1]:
        x.append(i[x[-1]])
    return np.array(x[::-1])


def structured(q, X, pos, th, tau, lam, mid, cap, turn=0.0, D=None):
    s = np.log(q + 1e-9) - tau * np.log(FREQ)
    B = bars(pos)
    G = [B[g] for g in groups(similar(X, B) if D is None else D, th)]
    for g in G:
        m = np.mean([s[a:a + 4] for a in g], 0)
        for a in g:
            s[a:a + 4] = m
    st = np.flatnonzero((pos == 0) | (pos == 2))
    st = st if len(st) and st[0] == 0 else np.r_[0, st]
    size = np.diff(np.append(st, len(q)))
    h = np.add.reduceat(s, st, 0)

    def decode(pen):
        g = h - size[:, None] * pen
        p = np.repeat(route(g, pos[st] == 0, lam, mid, turn), size)
        r = s - pen
        for b in G:
            C = np.array([p[a:a + 4] for a in b])
            v = [sum(r[a + np.arange(4), c].sum() for a in b) for c in C]
            for a in b:
                p[a:a + 4] = C[int(np.argmax(v))]
        return p

    pen = np.zeros(84)
    p = decode(pen)
    for _ in range(40):  # .1 per step, so at most 4 in log-probability
        n = np.bincount(p, minlength=84)
        if n.max() <= cap * len(p):
            break
        pen[n.argmax()] += .1
        p = decode(pen)
    return p


def stat(p, e, D, B):
    y, m, pos = e["y"], e["eval"], e["pos"]
    ch = np.flatnonzero((p[1:] != p[:-1]) & m[1:] & m[:-1]) + 1
    pc, r = e["X"][:, 60:72][m], [0, 0]
    for i, j in zip(*np.where(np.triu(D >= .9))):
        a, b = B[i] + np.arange(4), B[j] + np.arange(4)
        g = m[a] & m[b]
        r = [r[0] + (p[a] == p[b])[g].sum(), r[1] + g.sum()]
    A = np.array([a for a in B if m[a:a + 4].all()], int)
    two = p[A + 1] != p[A + 2] if len(A) else np.zeros(0, bool)
    same = np.array([a - 4 in A and (p[a:a + 4] == p[a - 4:a]).all() for a in A], bool)  # two chords, same two as the bar before
    return {k: float(v) for k, v in dict(two=two.sum(), swing=(two & same).sum(), bars=len(A), hit=(p == y)[m].sum(), n=m.sum(), odd=np.isin(pos[ch], (1, 3)).sum(), ch=len(ch), one=np.bincount(p[m]).max() / m.sum() > .5,
                                         mel=(pc * CT[p[m]]).sum(), sung=pc.sum(), uniq=len(np.unique(p[m])), rep=r[0] / r[1] if r[1] else 0, has=r[1] > 0).items()}


def table(R, base=None):
    t = lambda k: sum(r[k] for r in R)
    o = dict(exact=100 * t("hit") / t("n"), one_chord_songs=100 * t("one") / len(R), changes_per_bar=4 * t("ch") / t("n"), bars_changing_on_beat_3=100 * t("two") / t("bars"), same_two_chords_as_bar_before=100 * t("swing") / t("bars"), changes_on_beats_2_4=100 * t("odd") / max(t("ch"), 1),
             repeated_bars_same_chords=100 * t("rep") / t("has"), melody_fit=100 * t("mel") / t("sung"), chords_per_song=t("uniq") / len(R))
    o = {k: round(v, 2) for k, v in o.items()}
    if base:
        o["exact_minus_safe"] = [round(100 * float(v), 2) for v in bootstrap(R, base)]
    return o


def init(w):
    sg.W = w


def job(a):
    q, e, G = a
    B = bars(e["pos"])
    D = similar(e["X"], B)
    return [stat(q.argmax(1), e, D, B), stat(np.where(e["y"] < 0, 0, e["y"]), e, D, B)] + [stat(structured(q, e["X"], e["pos"], *g), e, D, B) for g in G]


def run(t, G):
    Q, E = load(t, True)
    with ProcessPoolExecutor(12, initializer=init, initargs=(moves(),)) as ex:
        return list(zip(*ex.map(job, [(q, e, G) for q, e in zip(Q, E)], chunksize=4)))


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        R = run("val", GRID)
        T, base = [table(r) for r in R[2:]], table(R[0])
        # Rule fixed before looking: lose at most 0.5 points of exact accuracy, no more changes on beat 3 than real songs, then fewest songs
        # with one chord on over half the beats.
        real = table(R[1])
        ok = [i for i, o in enumerate(T) if o["exact"] >= base["exact"] - .5 and o["bars_changing_on_beat_3"] <= real["bars_changing_on_beat_3"]]
        print("safe", base, "\nreal", real)
        for i in sorted(ok, key=lambda i: (T[i]["one_chord_songs"], -T[i]["exact"]))[:6]:
            print("th, tau, lam, mid, cap =", GRID[i], T[i])
        print("best exact", max((o["exact"], g) for o, g in zip(T, GRID)))
        a, b = min(ok, key=lambda i: (T[i]["one_chord_songs"], -T[i]["exact"])), max(range(len(T)), key=lambda i: T[i]["exact"])
        old = json.loads(SCFG.read_text()) if SCFG.exists() else {}  # keeps the settings of p5a.tempo_structure
        SCFG.write_text(json.dumps({**old, "structured": GRID[a], "most_exact": GRID[b]}))
    else:
        c, out = {k: v for k, v in json.loads(SCFG.read_text()).items() if k in ("structured", "most_exact")}, {}
        for t in ("val", "test"):
            R = run(t, [tuple(g) for g in c.values()])
            out[t] = dict(safe=table(R[0]), real=table(R[1]), **{n: table(r, R[0]) for n, r in zip(c, R[2:])})
            for k, v in out[t].items():
                print(t, k, v)
        (RUNS / "auto/R06/structure.json").write_text(json.dumps(dict(settings=c, **out), indent=1))
