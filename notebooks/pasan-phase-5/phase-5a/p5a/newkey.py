"""Melody-only score with the current and the learned key finder.  python -m p5a.newkey SPLIT MODEL...  (seed averages, then all together)

`true key` uses the normal key (from chords and melody). `soft` combines the two or three likeliest keys, weighted by the key finder.
"""
import json
import pickle
import sys

import numpy as np
import torch

from .auto import AUTO, CKPT, MODELS, ROOT, corpus, evals, make
from .config import RUNS
from .keyfinder import feats
from .keymix import acc, hits, rolled
from .metrics import bootstrap
from .train import DEV, predict


def main(t, names, run="R06"):
    torch.set_num_threads(2)
    E = evals()
    A, B = E[t], E[t + "_melkey"]
    S, z = pickle.loads((AUTO / "songs.pkl").read_bytes()), np.load(ROOT / "auto_keyfinder.npz")
    P = {}
    for a in A:
        l = feats(S[a["id"]]) / z["sc"] @ z["w"]
        P[a["id"]] = np.exp(l - l.max()) / np.exp(l - l.max()).sum()
    # The current melody-only frame is one global key k0; its value follows from the raw pitch classes.
    k0 = []
    for b in B:
        n = S[b["id"]]["notes"][S[b["id"]]["src"] == 0]
        raw = b["X"][:, 60:72].sum(0)
        h = np.zeros(12)
        for s, e, m in n:
            h[int(m) % 12] += max(0, min(e, len(b["y"])) - max(s, 0))
        k0.append(int(np.argmin([np.abs(np.roll(h, -k) - raw).sum() for k in range(12)])))
    rank = [np.argsort(-P[a["id"]]) for a in A]
    inputs = {"true key": [(A, None)], "current key": [(B, None)]}
    top = []
    for r in range(3):  # r-th likeliest key of the learned finder: move from k0 to that key
        d = [(k0[i] - rank[i][r]) % 12 for i in range(len(B))]
        top.append(([rolled([b], int(k))[0] for b, k in zip(B, d)], d))
    out, Q = {}, {}
    for n in names:
        fs = sorted((CKPT / f"auto/{run}").glob(f"{n}@s[0-9].pt"))
        M = []
        for f in fs:
            m = make(n)
            m.load_state_dict(torch.load(f, weights_only=False, map_location=DEV)["model"])
            M.append(m)
        def avg(X):
            c = corpus(X, MODELS[n].get("L", 64))
            return [sum(z) / len(M) for z in zip(*[[np.exp(l) for _, l in predict(m, c)] for m in M])]
        q = {"true key": avg(A), "current key": avg(B)}
        T = [[np.roll(x, -7 * k, 1) for x, k in zip(avg(X), d)] for X, d in top]  # back to the current frame
        q["learned key"] = T[0]
        for j in (2, 3):
            q[f"soft {j}"] = [sum(P[A[i]["id"]][rank[i][r]] * T[r][i] for r in range(j)) for i in range(len(A))]
        Q[n] = q
    if len(names) > 1:
        Q["+".join(names)] = {k: [sum(z) / len(names) for z in zip(*[Q[n][k] for n in names])] for k in Q[names[0]]}
    if "BiLSTM_key" in names:  # singing-only probabilities for p5a.suggest, in the frame of the current melody-only key
        (AUTO / f"{run}/voice_{t}.pkl").write_bytes(pickle.dumps(Q["+".join(names)]["soft 2"]))
    for n, q in Q.items():
        H = {k: hits(v, A if k == "true key" else B) for k, v in q.items()}
        out[n] = {k: round(acc(h), 2) for k, h in H.items()}
        out[n]["songs"] = {k: [h["hit"] for h in v] for k, v in H.items()}
        print(t, n, {k: v for k, v in out[n].items() if k != "songs"}, {k + " - current": [round(100 * float(x), 2) for x in bootstrap(H[k], H["current key"])] for k in ("learned key", "soft 2", "soft 3")}, flush=True)
    out["n"] = [float(a["eval"].sum()) for a in A]
    (RUNS / f"auto/{run}/newkey_{t}_{'+'.join(names)}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
