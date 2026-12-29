"""BPDR on a time grid (50 ms): correction = meant note minus hummed pitch. Data, boundary mistakes, whole-note pitch mistakes and scores shared by the two gates."""
import collections, json, pickle, sys
import numpy as np
from bpdr_sts.full_speed import full_speed; full_speed()
import reader_data as RD, train_key as TK
from bpdr_sts import hum_reader as H
OUT = RD.R / "results/reader/bpdr_free"; KINDS = ("normal", "split", "merge", "shift")

def rng_of(*x): return np.random.default_rng([ord(c) for c in "|".join(map(str, x))])

def edges(on, off, kind, rng):
    """the same sound with wrong note edges: a third of the notes cut in two, a third joined to the next, or all edges moved by about 60 ms"""
    N = [[float(a), float(b)] for a, b in zip(on, off)]
    if kind == "split":
        o = []
        for a, b in N:
            if b - a > .2 and rng.random() < .33: c = a + (b - a) * rng.uniform(.35, .65); o += [[a, c], [c, b]]
            else: o.append([a, b])
        return o
    if kind == "merge":
        o = []
        for a, b in N:
            if o and a - o[-1][1] < .25 and rng.random() < .33: o[-1][1] = b
            else: o.append([a, b])
        return o
    if kind == "shift": d = rng.normal(0, .06, len(N)); return [[max(0., a + d[i]), max(a + d[i] + .08, b + d[i] * .5)] for i, (a, b) in enumerate(N)]
    return N

def mistakes(T, how, rng):
    """cents to add to each written note"""
    n = len(T); u = T[:, 0] / T[-1, 1]
    if how == "bad": return rng.normal(0, 75, n) + rng.choice([-1, 1]) * 80 * (u - .5)
    if how == "real": return np.zeros(n)
    q = how; return rng.normal(0, 85 * q, n) + np.linspace(-.5, .5, n) * rng.normal(0, 130 * q) + (rng.random(n) < .12 * q) * rng.choice([-200, -100, 100, 200], n)

def spread(T, t, c):
    """a value per written note, held to the next note"""
    return np.asarray(c)[np.clip(np.searchsorted(T[:, 0] - .03, t, "right") - 1, 0, len(T) - 1)]

def right(T, t, pred):
    """share of the written notes' time with the right note; the whole tune may sit higher or lower; nothing heard = wrong"""
    i = np.searchsorted(T[:, 0], t, "right") - 1; ok = (i >= 0) & (t < T[np.clip(i, 0, None), 1]); d = (pred - T[np.clip(i, 0, None), 2])[ok]; g = d[np.isfinite(d)]
    return 0. if not len(g) else float((d == collections.Counter(np.round(g).tolist()).most_common(1)[0][0]).mean())

def load(k): z = np.load(RD.OUT / f"{k}.npz"); return {n: z[n] for n in ("t", "f", "v", "e", "T")}
