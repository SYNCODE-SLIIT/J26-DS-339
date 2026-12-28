"""Chord timing at prediction time: Viterbi decoding that makes chord changes easy or hard by beat position.

python -m p5a.rhythm RUN NAME      decodes the seed average of saved models; trains nothing

Change rates per beat position come from the human Hooktheory annotations (validation/test artists and titles removed
by `build`). `flat` uses one rate for every beat, so timing - flat shows what the bar position itself adds;
`free1` makes a change free on the likeliest beat of the bar and dearer elsewhere. The strength is
chosen on validation; test is only reported.
"""
import json
import sys

import numpy as np
import torch

from .auto import CKPT, RUNS, STORE, corpus, credit_table, evals, make
from .metrics import bootstrap
from .train import predict, score

STRENGTHS = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def rates():
    """P(chord changes when entering a beat), by metre and position; flat is the overall rate."""
    z = np.load(STORE / "index.npz")
    y, pos, met = (np.load(STORE / f"{k}.npy", mmap_mode="r") for k in ("y", "pos", "meter"))
    ch, n = np.zeros((13, 8)), np.zeros((13, 8))
    for i in np.flatnonzero(z["source"] == 1):
        a, b = z["off"][i], z["off"][i + 1]
        Y, q, m = y[a:b], pos[a:b], np.clip(met[a:b], 0, 12)
        ok = (Y[1:] >= 0) & (Y[:-1] >= 0)
        np.add.at(n, (m[1:][ok], q[1:][ok]), 1)
        np.add.at(ch, (m[1:][ok], q[1:][ok]), Y[1:][ok] != Y[:-1][ok])
    flat = ch.sum() / n.sum()
    return (ch + 20 * flat) / (n + 20), flat, n   # rare metres shrink to the flat rate


def decode(lp, r, w, free=None):
    """Best path of log-probabilities plus w * log P(stay or change); a change is spread over the 83 other chords.
    With `free` (the rate on the likeliest beat of the bar) changing costs nothing there and more on unlikelier beats."""
    if free is None:
        st, mv = w * np.log(1 - r), w * np.log(r / 83)
    else:
        lo = lambda x: np.log(x / (1 - x))
        st, mv = np.zeros(len(r)), -w * np.maximum(lo(free) - lo(r), 0)
    v, back = lp[0].copy(), []
    for t in range(1, len(lp)):
        b = v.argmax()
        keep = v + st[t] >= v[b] + mv[t]
        back.append(np.where(keep, np.arange(84), b))
        v = np.where(keep, v + st[t], v[b] + mv[t]) + lp[t]
    p = [int(v.argmax())]
    for b in reversed(back):
        p.append(int(b[p[-1]]))
    return np.array(p[::-1])


def main(run, name):
    torch.set_num_threads(4)
    E = evals()
    R, flat, n = rates()
    print("change rate in 4/4 by beat:", R[4, :4].round(3), "flat", round(flat, 3), "beats", n[4, :4])
    credit, files, out = credit_table(), sorted((CKPT / f"auto/{run}").glob(f"{name}@s[0-9].pt")), {}
    for k in ("val", "test"):
        c, tot = corpus(E[k]), None
        for f in files:
            m = make(name)
            m.load_state_dict(torch.load(f, weights_only=False)["model"])
            q = [np.exp(l) / len(files) for _, l in predict(m, c)]
            tot = q if tot is None else [a + b for a, b in zip(tot, q)]
        LP = [np.log(q + 1e-12) for q in tot]
        for kind in ("plain", "flat", "timing", "free1"):
            for w in [0.0] if kind == "plain" else STRENGTHS:
                P = []
                for lp, p in zip(LP, E[k]):
                    if kind == "plain":
                        P.append((lp.argmax(-1), lp))
                    else:
                        r = np.full(len(lp), flat) if kind == "flat" else R[np.clip(p["meter"], 0, 12), p["pos"]]
                        P.append((decode(lp, r, w, R[np.clip(p["meter"], 0, 12)].max(1) if kind == "free1" else None), lp))
                r, s = score(P, E[k])
                r["credit"] = sum(credit[p["y"][p["eval"]], q[p["eval"]]].sum() for (q, _), p in zip(P, E[k])) / r["n_beats"]
                out[f"{kind}@{w}|{k}"] = dict(result=r, songs=[{a: float(s_[a]) for a in ("hit", "n")} for s_ in s])
    best = {kind: max((w for w in STRENGTHS), key=lambda w: out[f"{kind}@{w}|val"]["result"]["acc"]) for kind in ("flat", "timing", "free1")}
    for k in ("val", "test"):
        print(f"\n{k}: strategy, accuracy, function, credit, change F1, predicted/true change rate")
        for key, v in out.items():
            if key.endswith("|" + k):
                r = v["result"]
                print(f"{key.split('|')[0]:12s}", *(f"{100 * r[c]:6.2f}" for c in ("acc", "func", "credit", "change_f1", "change_rate", "true_rate")))
        F, T, N, O = (out[f"{a}|{k}"]["songs"] for a in (f"flat@{best['flat']}", f"timing@{best['timing']}", "plain@0.0", f"free1@{best['free1']}"))
        d = lambda a, b: 100 * (sum(s["hit"] for s in a) - sum(s["hit"] for s in b)) / sum(s["n"] for s in a)
        for t, a, b in (("timing - plain", T, N), ("timing - flat", T, F), ("free1 - plain", O, N)):
            print(t, best, round(d(a, b), 2), (100 * bootstrap(a, b)).round(2))
    (RUNS / f"auto/{run}/rhythm_{name}.json").write_text(json.dumps(dict(best=best, scores=out), default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
