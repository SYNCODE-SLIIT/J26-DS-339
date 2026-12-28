"""Choose chords as a sequence with the saved R06 mix (3 J_long + 3 BiLSTM). No training.  python -m p5a.sequence val|test

beat/bar K : fill in the chords in K rounds, most confident beats (or bars) first; the later ones see the chosen chords
redo K     : start from the normal prediction, then K times hide every other 2-bar block and choose it again from its surroundings
prog L     : best path with chord-to-chord moves learned from Hooktheory; a move counts L * log P(next|now) / P(next)
Strengths are chosen on validation; test is only reported.
"""
import json
import sys

import numpy as np
import torch

from .auto import CKPT, MODELS, STORE, corpus, evals, make
from .config import RUNS
from .metrics import bootstrap
from .theory_check import collapse, g, lcs, one, runs
from .theory_check_order import shuffle
from .train import DEV


def load(names=("J_long", "BiLSTM"), run="R06"):
    M = []
    for n in names:
        for s in range(3):
            m = make(n)
            m.load_state_dict(torch.load(CKPT / f"auto/{run}/{n}@s{s}.pt", weights_only=False, map_location=DEV)["model"])
            M.append((n, m.eval()))
    return M


@torch.no_grad()
def probs(M, C, known):
    """Average probabilities of all models for every beat, given the chords in `known` (84 = unknown)."""
    tot = 0
    for n, m in M:
        c = C[MODELS[n].get("L", 64)]
        acc, cnt = torch.zeros(len(c.y), 84, device=DEV), torch.zeros(len(c.y), 1, device=DEV)
        for idx in torch.arange(len(c), device=DEV).split(128):
            b = c.batch(idx)
            q = torch.where(b["ok"], c.start[idx][:, None] + torch.arange(c.L, device=DEV), c.start[idx][:, None])
            lp = m(b, known=torch.where(b["ok"], known[q], 84)).log_softmax(-1)
            ok = b["ok"]
            acc.index_add_(0, q[ok], lp[ok]), cnt.index_add_(0, q[ok], torch.ones(int(ok.sum()), 1, device=DEV))
        tot = tot + (acc / cnt.clamp(min=1)).softmax(-1)
    return tot / len(M)


def rounds(M, C, unit, K):
    """`unit` numbers the pieces that are decided together."""
    off, N = C[64].off, len(unit)
    known, final = torch.full((N,), 84, device=DEV), None
    size = torch.zeros(int(unit.max()) + 1, device=DEV).index_add_(0, unit, torch.ones(N, device=DEV))
    song = torch.repeat_interleave(torch.arange(len(off) - 1), torch.as_tensor(np.diff(off))).to(DEV)
    for k in range(1, K + 1):
        p = probs(M, C, known)
        free = known == 84
        final = p.argmax(1) if final is None else torch.where(free, p.argmax(1), final)
        if k == K:
            return final.cpu().numpy()
        conf = torch.zeros(len(size), device=DEV).index_add_(0, unit, p.max(1).values) / size
        conf = torch.where(free, conf[unit], 2.0)  # decided pieces stay decided
        c, s = conf.cpu().numpy(), song.cpu().numpy()
        rank = np.empty(N)
        o = np.lexsort((-c, s))
        rank[o] = np.arange(N) - np.asarray(off)[s[o]]
        take = torch.as_tensor(rank < np.diff(off)[s] * k / K).to(DEV)
        known = torch.where(take, final, 84)


def redo(M, C, block, K):
    x = probs(M, C, torch.full((len(block),), 84, device=DEV)).argmax(1)
    for k in range(K):
        hide = block % 2 == k % 2
        x = torch.where(hide, probs(M, C, torch.where(hide, 84, x)).argmax(1), x)
    return x.cpu().numpy()


def moves():
    """Chord-to-chord moves in the human annotations (validation and test artists were already removed)."""
    z, y = np.load(STORE / "index.npz"), np.load(STORE / "y.npy", mmap_mode="r")
    n = np.zeros((84, 84))
    for i in np.flatnonzero(z["source"] == 1):
        s = np.asarray(y[z["off"][i]:z["off"][i + 1]])
        c = np.flatnonzero((s[1:] != s[:-1]) & (s[1:] >= 0) & (s[:-1] >= 0))
        np.add.at(n, (s[c], s[c + 1]), 1)
    pn = (n.sum(0) + .5) / (n.sum() + 42)
    P = (n + 20 * pn) / (n.sum(1, keepdims=True) + 20)
    W = np.log(P / pn)
    np.fill_diagonal(W, 0)
    return W


def path(lp, W, lam):
    v, back = lp[0], []
    for t in range(1, len(lp)):
        s = v[:, None] + lam * W
        i = s.argmax(0)
        back.append(i)
        v = s[i, np.arange(84)] + lp[t]
    x = [v.argmax()]
    for i in back[::-1]:
        x.append(i[x[-1]])
    return np.array(x[::-1])


def judge(P, E):
    S, rng = [], np.random.default_rng(0)
    for i, (p, e) in enumerate(zip(P, E)):
        r = one((p, e, i))
        y, m = e["y"], e["eval"]
        r["one"], r["uniq"], r["song"] = float(np.bincount(p[m]).max() / m.sum() > .5), float(len(np.unique(p[m]))), 1.
        r["ord"] = r["ordn"] = 0.
        for a, b in runs(m):
            x, z = collapse(p[a:b]), collapse(y[a:b])
            r["ord"] += 2 * (lcs(x, z) - np.mean([lcs(shuffle(x, rng), z) for _ in range(3)]))
            r["ordn"] += len(x) + len(z)
        S.append(r)
    f = lambda a, b: round(100 * g(S, a) / g(S, b), 2)
    return S, dict(exact=f("hit", "n"), order=round(200 * g(S, "lcs") / g(S, "ordn"), 1), order_above_shuffled=f("ord", "ordn"), moves1=f("ch1", "ch_n"), moves4=f("ch4", "ch_n"),
                   melody=f("fit", "mel"), changes=round(g(S, "pch") / g(S, "ch_n"), 2), uniq=round(g(S, "uniq") / len(S), 2), one_chord=f("one", "song"))


if __name__ == "__main__":
    t = sys.argv[1]
    E = evals()[t]
    C, M = {L: corpus(E, L) for L in (64, 256)}, load()
    off = np.asarray(C[64].off)
    N = off[-1]
    split = lambda x: [x[a:b] for a, b in zip(off[:-1], off[1:])]
    pos = np.concatenate([e["pos"] for e in E])
    bar = np.cumsum((pos == 0) | np.isin(np.arange(N), off[:-1])) - 1
    B, beat = torch.as_tensor(bar, device=DEV), torch.arange(N, device=DEV)
    base = probs(M, C, torch.full((N,), 84, device=DEV)).cpu().numpy()
    P = {"normal": split(base.argmax(1))}
    for K in (4, 10):
        P[f"beat {K}"], P[f"bar {K}"] = split(rounds(M, C, beat, K)), split(rounds(M, C, B, K))
    for K in (2, 6):
        P[f"redo {K}"] = split(redo(M, C, B // 2, K))
    W, lp = moves(), split(np.log(base + 1e-12))
    for lam in (.1, .2, .4, .8):
        P[f"prog {lam}"] = [path(l, W, lam) for l in lp]
    out, S0 = {}, None
    for n, p in P.items():
        S, r = judge(p, E)
        S0 = S0 or S
        d = lambda a, b: [round(100 * float(v), 2) for v in bootstrap(S, S0, key=(a, b))]
        out[n] = dict(r, d_exact=d("hit", "n"), d_moves1=d("ch1", "ch_n"), d_order=d("ord", "ordn"))
        print(t, n, out[n], flush=True)
    (RUNS / f"auto/R06/sequence_{t}.json").write_text(json.dumps(out, indent=1))
