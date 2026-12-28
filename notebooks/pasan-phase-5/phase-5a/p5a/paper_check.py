"""Scores the saved J_ft (R04, seeds averaged) the ways published papers do. Trains nothing.

python -m p5a.paper_check val|hook
hook = Hooktheory's own validation sections (human chords, melody and key), never trained on. Songs whose artist and title
also occur in the training part are dropped.
"""
import json
import sys

import numpy as np
import torch

from .auto import CKPT, corpus, evals, make
from .config import RUNS
from .dataset import eval_mask, prepare
from .sources import load_hooktheory, norm
from .train import predict

torch.set_num_threads(2)
MM = np.array([(c // 7) * 2 + (c % 7 in (1, 3, 4)) for c in range(84)])  # major-like / minor-like, 24 classes
which = sys.argv[1]


def songs():
    if which == "val":
        return evals()["val"]
    H = load_hooktheory()
    seen = {(norm(h["artist"]), norm(h["title"])) for h in H if h["split"] != "VALID"}
    P = [prepare(h, h["key"]) for h in H if h["split"] == "VALID" and (norm(h["artist"]), norm(h["title"])) not in seen]
    for p in P:
        p["eval"] = (p["y"] >= 0) if p["cov"].mean() > 0.35 else np.zeros(len(p["y"]), bool)
    return [p for p in P if p["eval"].any()]


def pooled(c, stage):
    q = None
    F = sorted((CKPT / "auto/R04").glob(f"J_ft@s[0-9]{stage}.pt"))
    ms = []
    for f in F:
        m = make("J_ft")
        m.load_state_dict(torch.load(f, weights_only=False)["model"])
        o = [np.exp(l) / len(F) for _, l in predict(m, c)]
        q = o if q is None else [a + b for a, b in zip(q, o)]
        ms.append(m.eval())
    return q, ms


def main():
    S = songs()
    c = corpus(S)
    R = dict(songs=len(S), beats=int(sum(s["eval"].sum() for s in S)))
    for stage in ("_joint", ""):
        q, ms = pooled(c, stage)
        P, Y = np.concatenate([a[s["eval"]] for a, s in zip(q, S)]), np.concatenate([s["y"][s["eval"]] for s in S])
        P24 = np.stack([P[:, MM == k].sum(1) for k in range(24)], 1)
        r = R["joint stage" if stage else "tuned on new songs"] = {}
        r["exact 84"] = (P.argmax(1) == Y).mean()
        r["always most common chord"] = np.bincount(Y).max() / len(Y)
        r["24 major/minor"] = (P24.argmax(1) == MM[Y]).mean()
        r["root"] = (P.argmax(1) // 7 == Y // 7).mean()
        r["top 3"] = (np.argsort(-P, 1)[:, :3] == Y[:, None]).any(1).mean()
        r["top 5"] = (np.argsort(-P, 1)[:, :5] == Y[:, None]).any(1).mean()
        hit, hit24, n = 0, 0, 0
        for a, s in zip(q, S):  # one chord per bar: the bar's longest chord against the bar's pooled prediction
            st = np.r_[np.flatnonzero(s["pos"] == 0), len(s["y"])]
            for u, v in zip(st[:-1], st[1:]):
                m = s["eval"][u:v]
                if m.sum() < 2:
                    continue
                t = np.bincount(s["y"][u:v][m]).argmax()
                z = np.log(a[u:v][m] + 1e-9).sum(0)
                hit, hit24, n = hit + (z.argmax() == t), hit24 + (MM[z.argmax()] == MM[t]), n + 1
        r["one chord per bar, 84"], r["one chord per bar, 24"], r["bars"] = hit / n, hit24 / n, n
        per = np.array([(a[s["eval"]].argmax(1) == s["y"][s["eval"]]).mean() for a, s in zip(q, S)])
        r["song accuracy 10/50/90 percentile"] = np.percentile(per, [10, 50, 90]).round(3).tolist()
    # The last model set is the tuned one; use the joint one for Hooktheory, which it was trained with.
    if which == "hook":
        ms = pooled(c, "_joint")[1]
    # What a next-chord score looks like when the TRUE earlier chords are given (teacher forcing), on up to 200 windows.
    ev = torch.from_numpy(np.concatenate([s["eval"] for s in S]))
    step = [i for i in range(len(c)) if (int(c.start[i]) - c.off[int(c.sid[i])]) % 64 < 32 and ev[int(c.start[i])]]
    idx = torch.tensor(np.random.default_rng(0).permutation(step)[:200])
    b, m = c.batch(idx), ms[0]
    qix = (c.start[idx][:, None] + torch.arange(64)).clamp(max=len(ev) - 1)
    ok = b["ok"] & ev[qix] & (b["y"] >= 0)
    y = b["y"]
    ok[:, 0] = False
    ok[:, 1:] &= y[:, :-1] >= 0
    known, H = torch.where(y >= 0, y, 84), {}
    with torch.no_grad():
        free = m(b).argmax(-1)
        past = torch.zeros_like(y)
        for t in range(1, 64):
            k = known.clone()
            k[:, t:] = 84
            past[:, t] = m(b, known=k)[:, t].argmax(-1)
    copy = torch.full_like(y, -1)
    copy[:, 1:] = y[:, :-1]
    ch = ok & (copy != y)
    for n, p in (("melody only", free), ("true earlier chords given", past), ("just repeat the previous true chord", copy)):
        H[n] = dict(all=float((p == y)[ok].float().mean()), at_chord_changes=float((p == y)[ch].float().mean()))
    R["next-chord scoring"] = H
    f = RUNS / f"auto/paper_check_{which}.json"
    f.write_text(json.dumps(R, indent=1, default=float))
    print(f.read_text())


main()
