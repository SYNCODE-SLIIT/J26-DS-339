"""Do the 'wrong' chords still make musical sense? Uses saved predictions only.  python -m p5a.theory_check [val|test]

Controls, because looser rules raise every score:
  tonic      always I
  othersong  the best mix's predictions for a different song (knows typical pop harmony, not this melody)
  moved      the best mix's own predictions for this song, rotated by a random 8+ beats (right chords, wrong place)
  reordered  (order test only) the predicted chords of each passage in random order
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .auto import AUTO, evals
from .config import RUNS
from .harmony import CHORD_TONES as CT
from .metrics import bootstrap

NAMES = "C Db D Eb E F Gb G Ab A Bb B".split()
ROM = "I bII II bIII III IV bV V bVI VI bVII VII".split()
FAM = ["", "m", "7", "dim", "m7b5", "aug", "sus"]
name = lambda c: f"{ROM[c // 7]}{FAM[c % 7]}"
FN = np.full(12, -1)
for r, g in {0: 0, 9: 0, 4: 0, 2: 1, 5: 1, 7: 2, 11: 2}.items():
    FN[r] = g
COMMON = CT @ CT.T
CONS = np.array([1, -1, -1, 1, 1, 0, -1, 1, 1, 1, -1, -1.])  # Yeh et al. pitch consonance, on pitch classes
PCS = np.stack([[np.mean([CONS[(m - n) % 12] for n in np.flatnonzero(CT[c])]) for m in range(12)] for c in range(84)])


def runs(m):
    d = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    return [(a, b) for a, b in zip(d[::2], d[1::2]) if b - a >= 16]


def collapse(x):
    return x[np.r_[True, x[1:] != x[:-1]]]


def lcs(a, b):
    v = np.zeros(len(b) + 1, int)
    for x in a:
        w = v.copy()
        for j, y in enumerate(b):
            w[j + 1] = v[j] + 1 if x == y else max(v[j + 1], w[j])
        v = w
    return v[-1]


def warp(p, y, w):
    """Most beats of y matched when the prediction may be stretched by up to w beats, always keeping its order."""
    T, D = len(y), 2 * w + 1
    q = np.arange(T)[:, None] + np.arange(-w, w + 1)
    ok = (q >= 0) & (q < T)
    hit = np.where(ok, p[q.clip(0, T - 1)] == y[:, None], -1e9).astype(float)
    v = hit[0]
    for t in range(1, T):  # position may stay or move forward: offset d can come from any offset <= d + 1
        best = np.maximum.accumulate(v)
        v = hit[t] + np.r_[best[1:], best[-1]]
    return v.max()


def one(a):
    p, e, seed = a
    y, m, X = e["y"], e["eval"], e["X"]
    r, rng = {}, np.random.default_rng(seed)
    P, Y = p[m], y[m]
    r["n"], r["hit"] = len(Y), (P == Y).sum()
    # 1. what kind of mistake
    w = P != Y
    r["wrong"] = w.sum()
    root = P // 7 == Y // 7
    fn = (FN[P // 7] == FN[Y // 7]) & (FN[Y // 7] >= 0)
    two = COMMON[P, Y] >= 2
    r["w_root"], r["w_sub"] = (w & root).sum(), (w & ~root & two & fn).sum()
    r["w_two"], r["w_fn"] = (w & ~root & two & ~fn).sum(), (w & ~root & ~two & fn).sum()
    r["sens"] = r["hit"] + r["w_root"] + r["w_sub"]
    # 2. right chord nearby, order kept, over uninterrupted scored passages
    for k in ("seq_n", "ch_n", "pch", "lcs", "lp", "ly", "lcs_re", "adj") + tuple(f"warp{i}" for i in (0, 1, 2, 4)) + tuple(f"ch{i}" for i in (0, 1, 2, 4)) + tuple(f"lag{i}" for i in range(-3, 4)):
        r[k] = 0
    for a0, b0 in runs(m):
        q, z = p[a0:b0], y[a0:b0]
        r["seq_n"] += len(z)
        for i in (0, 1, 2, 4):
            r[f"warp{i}"] += warp(q, z, i) if i else (q == z).sum()
        cz, cq = np.flatnonzero(z[1:] != z[:-1]) + 1, np.flatnonzero(q[1:] != q[:-1]) + 1
        r["ch_n"], r["pch"] = r["ch_n"] + len(cz), r["pch"] + len(cq)
        for c in cz:  # the same chord-to-chord move, i beats early or late at most
            d = [abs(c - k) for k in cq if q[k - 1] == z[c - 1] and q[k] == z[c]]
            for i in (0, 1, 2, 4):
                r[f"ch{i}"] += bool(d) and min(d) <= i
        near = np.zeros(len(z), bool)
        near[1:] |= q[1:] == z[:-1]
        near[:-1] |= q[:-1] == z[1:]
        r["adj"] += (near & (q != z)).sum()
        sq, sz = collapse(q), collapse(z)
        r["lcs"] += lcs(sq, sz)
        r["lp"], r["ly"] = r["lp"] + len(sq), r["ly"] + len(sz)
        r["lcs_re"] += np.mean([lcs(rng.permutation(sq), sz) for _ in range(5)])
        for i in range(-3, 4):  # accuracy if every prediction were moved i beats later; same beats for all i
            t = np.arange(3, len(z) - 3)
            r[f"lag{i}"] += (q[t - i] == z[t]).sum()
        r["lag_n"] = r.get("lag_n", 0) + len(z) - 6
    r.setdefault("lag_n", 0)
    # 3. fit with the melody (duration-weighted pitch classes; input features, already in the key's frame)
    pcp = X[:, 60:72][m]
    s = pcp.sum(1)
    r["mel"], r["fit"], r["fit_y"] = s.sum(), (pcp * CT[P]).sum(), (pcp * CT[Y]).sum()
    r["pcs"], r["pcs_y"] = (pcp * PCS[P]).sum(), (pcp * PCS[Y]).sum()
    k = w & (s > 0)
    fp, fy = (pcp * CT[P]).sum(1)[k], (pcp * CT[Y]).sum(1)[k]
    r["wm"], r["w_better"], r["w_equal"] = k.sum(), (fp > fy + 1e-6).sum(), (abs(fp - fy) <= 1e-6).sum()
    # 4. movement: what follows a dominant chord
    for tag, x in (("p", p), ("y", y)):
        for a0, b0 in runs(m):
            g = collapse(x[a0:b0])
            f = FN[g // 7]
            d = f[:-1] == 2
            r["dom_" + tag] = r.get("dom_" + tag, 0) + (d & (f[1:] != 2)).sum()
            r["dt_" + tag] = r.get("dt_" + tag, 0) + (d & (f[1:] == 0)).sum()
        r.setdefault("dom_" + tag, 0), r.setdefault("dt_" + tag, 0)
    return {k: float(v) for k, v in r.items()}


RATE = {"exact": ("hit", "n"), "same root or close substitute": ("sens", "n"),
        "mistakes: same root, other type": ("w_root", "wrong"), "mistakes: close substitute (2+ shared notes, same function)": ("w_sub", "wrong"),
        "mistakes: 2+ shared notes, other function": ("w_two", "wrong"), "mistakes: same function only": ("w_fn", "wrong"),
        **{f"stretched up to {i} beats": (f"warp{i}", "seq_n") for i in (0, 1, 2, 4)},
        "beats wrong but equal to the chord 1 beat away": ("adj", "seq_n"),
        **{f"true chord moves found within {i} beats": (f"ch{i}", "ch_n") for i in (0, 1, 2, 4)},
        "melody time on chord notes": ("fit", "mel"), "melody time on chord notes, true chords": ("fit_y", "mel"),
        "consonance": ("pcs", "mel"), "consonance, true chords": ("pcs_y", "mel"),
        "mistakes that fit the melody better than the true chord": ("w_better", "wm"), "mistakes that fit equally": ("w_equal", "wm"),
        "dominant goes to tonic": ("dt_p", "dom_p"), "dominant goes to tonic, true chords": ("dt_y", "dom_y")}
g = lambda S, k: sum(s[k] for s in S)


def main(t):
    E = evals()[t]
    A = {n: pickle.loads((AUTO / f"R06/avg_{n}.pkl").read_bytes()) for n in ("J_long", "BiLSTM", "J_ft")}
    am = lambda k, *n: [sum(z).argmax(1) for z in zip(*[A[i][k] for i in n])]
    best = am(t, "J_long", "BiLSTM")
    N, rng = len(E), np.random.default_rng(0)
    sets = {"best mix": [best], "old mix": [am(t, "J_ft", "BiLSTM")], "J_long": [am(t, "J_long")], "BiLSTM": [am(t, "BiLSTM")],
            "tonic": [[np.zeros(len(e["y"]), int) for e in E]], "othersong": [], "moved": []}
    for _ in range(5):
        k = int(rng.integers(1, N))
        sets["othersong"].append([np.resize(best[(i + k) % N], len(E[i]["y"])) for i in range(N)])
        sets["moved"].append([np.roll(p, int(rng.integers(8, max(9, len(p) - 8)))) for p in best])
    S = {}
    with ProcessPoolExecutor(4) as ex:
        for n, L in sets.items():
            R = [list(ex.map(one, [(p, e, i) for i, (p, e) in enumerate(zip(Q, E))], chunksize=16)) for Q in L]
            S[n] = [{k: np.mean([r[i][k] for r in R]) for k in R[0][0]} for i in range(N)]
    out = dict(split=t, rates={}, vs={}, lag={})
    for q, (a, b) in RATE.items():
        out["rates"][q] = {n: round(100 * g(s, a) / max(g(s, b), 1), 1) for n, s in S.items()}
        print(f"{q:62s}", out["rates"][q])
    out["rates"]["order (LCS F1)"] = {n: round(200 * g(s, "lcs") / (g(s, "lp") + g(s, "ly")), 1) for n, s in S.items()}
    out["rates"]["order, same chords shuffled"] = {n: round(200 * g(s, "lcs_re") / (g(s, "lp") + g(s, "ly")), 1) for n, s in S.items()}
    out["rates"]["order: share of true sequence recovered"] = {n: round(100 * g(s, "lcs") / g(s, "ly"), 1) for n, s in S.items()}
    out["rates"]["predicted changes per true change"] = {n: round(g(s, "pch") / g(s, "ch_n"), 2) for n, s in S.items()}
    for q in list(out["rates"])[-4:]:
        print(f"{q:62s}", out["rates"][q])
    print("beats in passages / scored", g(S["tonic"], "seq_n") / g(S["tonic"], "n"))
    out["lag"] = {i: round(100 * g(S["best mix"], f"lag{i}") / g(S["best mix"], "lag_n"), 2) for i in range(-3, 4)}
    print("accuracy if all predictions move i beats later:", out["lag"])
    print("== best mix minus control, 95% by song")
    for q in ("exact", "same root or close substitute", "mistakes: close substitute (2+ shared notes, same function)", "stretched up to 1 beats", "stretched up to 2 beats", "stretched up to 4 beats",
              "true chord moves found within 1 beats", "true chord moves found within 4 beats", "melody time on chord notes"):
        a, b = RATE[q]
        for c in ("tonic", "othersong", "moved"):
            lo, hi = bootstrap(S["best mix"], S[c], key=(a, b))
            out["vs"][f"{q}|{c}"] = d = [round(100 * v, 1) for v in (g(S["best mix"], a) / g(S["best mix"], b) - g(S[c], a) / max(g(S[c], b), 1), lo, hi)]
            print(f"{q:62s} vs {c:10s}", d)
    lo, hi = bootstrap([dict(a=2 * (s["lcs"] - s["lcs_re"]), b=s["lp"] + s["ly"]) for s in S["best mix"]], key=("a", "b"))
    out["vs"]["order minus shuffled order"] = [round(100 * float(v), 1) for v in (lo, hi)]
    print("order minus same chords shuffled, interval:", out["vs"]["order minus shuffled order"])
    m = np.concatenate([e["eval"] for e in E])
    y, p = np.concatenate([e["y"] for e in E])[m], np.concatenate(best)[m]
    out["when_true"] = {}
    for c in np.argsort(-np.bincount(y, minlength=84))[:7]:
        b = np.bincount(p[y == c], minlength=84)
        base = np.bincount(p[y != c], minlength=84) / (y != c).sum()
        out["when_true"][name(c)] = [(name(k), round(100 * b[k] / b.sum(), 1), round(100 * base[k], 1)) for k in np.argsort(-b)[:5]]
        print("true", name(c), f"{(y == c).mean():.1%}", "predicted (share here, share elsewhere):", out["when_true"][name(c)])
    (RUNS / f"auto/R06/theory_{t}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
