"""Can harmonic function (tonic / predominant / dominant) help Roman numerals? Uses saved models, trains nothing.

python -m p5a.function_check
"""
import json

import numpy as np
import torch

from .auto import CKPT, GROUP, corpus, evals, make
from .config import RUNS
from .harmony import FUNCTION
from .metrics import bootstrap
from .train import DEV, predict

torch.set_num_threads(3)
# Group 0 tonic, 1 predominant, 2 dominant, 3 other. BY_ROOT: every chord on a scale degree (used by FuncFirst).
# THEORY: as the notes' table, plus iii as tonic, and the dominants of the relative minor (III, III7, bvi dim) as dominant.
BY_ROOT = GROUP.numpy()
THEORY = np.where(FUNCTION < 0, 3, FUNCTION)
THEORY[4 * 7 + 1] = 0
for r, f in ((4, 0), (4, 2), (8, 3), (8, 4)):
    THEORY[r * 7 + f] = 2


def probs(run, names, c, func_head=False):
    """Average of each model's seed average; optionally FuncFirst's own function predictions."""
    P, F = [], []
    for n in names:
        files = sorted((CKPT / f"auto/{run}").glob(f"{n}@s[0-9].pt"))
        q = None
        for p in files:
            m = make(n)
            m.load_state_dict(torch.load(p, weights_only=False)["model"])
            o = [np.exp(l) / len(files) for _, l in predict(m, c)]
            q = o if q is None else [a + b for a, b in zip(q, o)]
            if func_head:
                m.eval()
                N = torch.zeros(len(c.y), 4)
                with torch.no_grad():
                    for idx in torch.arange(len(c), device=DEV).split(256):
                        b = c.batch(idx)
                        m(b)
                        k = (c.start[idx][:, None] + torch.arange(c.L))[b["ok"]]
                        N.index_add_(0, k, m.fn_logits.log_softmax(-1)[b["ok"]])
                F.append(np.exp(N.numpy() / np.maximum(1, count(c))))
        P.append(q)
    P = [sum(z) / len(P) for z in zip(*P)]
    if not func_head:
        return P
    F = sum(f / f.sum(1, keepdims=True) for f in F) / len(F)
    return P, [F[c.off[i]:c.off[i + 1]] for i in range(len(c.songs))]


def count(c):
    n = torch.zeros(len(c.y), 1)
    for idx in torch.arange(len(c)).split(256):
        b = c.batch(idx)
        k = (c.start[idx][:, None] + torch.arange(c.L))[b["ok"]]
        n.index_add_(0, k, torch.ones(len(k), 1))
    return n.numpy()


def stats(c, hits):
    return [dict(hit=float(h[s["eval"]].sum()), n=float(s["eval"].sum())) for h, s in zip(hits, c.songs)]


def acc(S):
    return sum(s["hit"] for s in S) / sum(s["n"] for s in S)


def show(k, S, ref=None):
    r = dict(acc=round(acc(S), 4))
    if ref is not None:
        r["diff"], r["ci"] = round(acc(S) - acc(ref), 4), [round(float(v), 4) for v in bootstrap(S, ref)]
    print(f"  {k:62s}", r)
    return r


def main():
    E, R = evals(), {}
    for split in ("val", "test"):
        c = corpus(E[split])
        Y = [s["y"].clip(0) for s in c.songs]  # unlabelled beats are never scored, so the clipped value is not used
        T = probs("R02", ["J_ft", "BiLSTM"], c)
        P, H = probs("R01", ["FuncFirst"], c, True)
        J = probs("R01", ["J_ft"], c)
        out = R[split] = {}
        print("==", split)
        base = stats(c, [p.argmax(1) == y for p, y in zip(T, Y)])
        out["numeral"] = show("numeral, best mix", base)
        y = np.concatenate([a[s["eval"]] for a, s in zip(Y, c.songs)])
        for gn, g in (("by_root", BY_ROOT), ("theory", THEORY)):
            G = np.eye(4)[g]
            share = np.bincount(g[y], minlength=4) / len(y)
            print(" ", gn, "shares T/PD/D/other", share.round(3))
            o = out[gn] = dict(shares=share.tolist())
            a = stats(c, [g[p.argmax(1)] == g[t] for p, t in zip(T, Y)])
            o["from_numeral"] = show("function of the predicted numeral", a)
            s = stats(c, [(p @ G).argmax(1) == g[t] for p, t in zip(T, Y)])
            o["summed"] = show("function by summing numeral probabilities", s, a)
            fp, ft = np.concatenate([(p @ G).argmax(1)[q["eval"]] for p, q in zip(T, c.songs)]), g[y]
            o["recall"] = [round(float((fp == k)[ft == k].mean()), 3) for k in range(4)]
            print("   recall T/PD/D/other", o["recall"])
            o["exact_if_function_right"] = float((np.concatenate([p.argmax(1)[q["eval"]] for p, q in zip(T, c.songs)]) == y)[fp == ft].mean())
            two = stats(c, [np.where(g[None] == (p @ G).argmax(1)[:, None], p, 0).argmax(1) == t for p, t in zip(T, Y)])
            o["two_step"] = show("choose function first, then numeral inside it", two, base)
            ora = stats(c, [np.where(g[None] == g[t][:, None], p, 0).argmax(1) == t for p, t in zip(T, Y)])
            o["oracle"] = show("numeral if the TRUE function were given", ora, base)
            print("   exact when function right", round(o["exact_if_function_right"], 3))
        G = np.eye(4)[BY_ROOT]
        a = stats(c, [(p @ G).argmax(1) == BY_ROOT[t] for p, t in zip(J, Y)])
        h = stats(c, [q.argmax(1) == BY_ROOT[t] for q, t in zip(H, Y)])
        out["head_vs_summed"] = show("R01 FuncFirst function head, against summed J_ft (by_root)", h, a)
        # Reweight the best mix with the specialist: p(numeral) * (specialist function / own function)^w
        for w in (0.25, 0.5, 1.0):
            z = stats(c, [(p * ((q @ G.T) / (p @ G @ G.T + 1e-9)) ** w).argmax(1) == t for p, q, t in zip(T, H, Y)])
            out[f"rescore_{w}"] = show(f"best mix rescored by the function head, weight {w}", z, base)
    (RUNS / "auto/function_check.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
