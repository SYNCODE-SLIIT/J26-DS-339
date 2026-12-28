"""Melody-only key: training shifts, and a better key finder.
python -m p5a.keyfinder shifts   writes store/key_shift.npy (how far the melody-only key frame is from the normal one, per beat)
python -m p5a.keyfinder fit      learns a key finder from training songs only and compares it with the current one
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .auto import AUTO, ROOT, SPLIT, STORE, evals
from .keys import KeyModel
from .sources import load_hooktheory, norm


def setup(run="R06"):
    """The same songs, order and key model as `build(run)`."""
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    S = [S[i] for i in json.loads((AUTO / run / "snapshot_ids.json").read_text())]
    sp = json.loads(SPLIT.read_text())
    ids = set(sp["test"]) | set(sp["val"])
    held = [s for s in S if s["id"] in ids]
    ha, ht = {norm(s["artist"]) for s in held}, {norm(s["title"]) for s in held}
    clean = lambda s: norm(s["artist"]) not in ha and norm(s["title"]) not in ht
    hook = [h for h in load_hooktheory() if clean(h)]
    return [s for s in S if clean(s)], hook, {s["id"]: s for s in held}, KeyModel(hook)


KM = None


def _keys(s):
    return KM.estimate(s)[0], KM.estimate(s, modulate=False, use_chords=False)[0]


def _init(km):
    global KM
    KM = km


def keys(songs, km):
    with ProcessPoolExecutor(5, initializer=_init, initargs=(km,)) as ex:
        return list(ex.map(_keys, songs, chunksize=32))


def shifts():
    train, _, held, km = setup()
    K = keys(train, km)
    off = np.load(STORE / "index.npz")["off"]
    assert [len(a) for a, _ in K] == np.diff(off)[:len(K)].tolist(), "songs do not line up with the store"
    d = np.zeros(off[-1], np.int64)
    for i, (a, b) in enumerate(K):
        d[off[i]:off[i + 1]] = (a - b) % 12
    np.save(STORE / "key_shift.npy", d)
    # The shift must turn the normal validation inputs into the melody-only-key ones exactly.
    E = evals()
    for a, b in list(zip(E["val"], E["val_melkey"]))[:60]:
        k1, k2 = (km.estimate(held[a["id"]], **kw)[0] for kw in ({}, dict(modulate=False, use_chords=False)))
        X, y = roll(torch.tensor(a["X"]), torch.tensor(a["y"]), torch.tensor((k1 - k2) % 12))
        assert np.allclose(X.numpy(), b["X"], atol=1e-6) and (y.numpy() == b["y"]).all()
    print("beats of new training songs with another key frame:", round(float((d[:off[len(K)]] != 0).mean()), 3), "| roll check passed")


def roll(X, y, d):
    """Moves melody and chord of each beat up by d semitones. X: ... x 74, y and d: ..."""
    i = (torch.arange(12) - d[..., None]) % 12
    X = X.clone()
    for o in (0, 15, 30, 45, 60):
        X[..., o:o + 12] = X[..., o:o + 12].gather(-1, i)
    return X, torch.where(y >= 0, (y + 7 * d) % 84, y)


def feats(s):
    """12 keys x features, all relative to the candidate key: note time overall, on beat 1, at phrase ends, in long notes, and steps between notes."""
    n = s["notes"][s["src"] == 0]
    n = n[np.argsort(n[:, 0])]
    F = np.zeros((5, 12))
    G = np.zeros((12, 12))
    if len(n):
        pc, d = n[:, 2].astype(int) % 12, np.clip(n[:, 1] - n[:, 0], 0, 4)
        b = np.clip(np.floor(n[:, 0]).astype(int), 0, len(s["pos"]) - 1)
        gap = np.r_[n[1:, 0] - n[:-1, 1], 9]
        for f, w in enumerate((d, d * (s["pos"][b] == 0), d * (gap > 1), d * (d >= 1.5), d * (np.r_[9, gap[:-1]] > 1))):
            np.add.at(F[f], pc, w)
        np.add.at(G, (pc[:-1], pc[1:]), (gap[:-1] < 1).astype(float))
    F, G = F / np.maximum(F.sum(1, keepdims=True), 1e-6), G / max(G.sum(), 1e-6)
    return np.stack([np.r_[np.roll(F, -k, 1).ravel(), np.roll(G, (-k, -k), (0, 1)).ravel()] for k in range(12)]).astype(np.float32)


def fit():
    train, hook, held, km = setup()
    sp = json.loads(SPLIT.read_text())
    ev = {t: [held[p["id"]] for p in evals()[t]] for t in ("val", "test")}
    main = lambda k: int(np.bincount(k, minlength=12).argmax())
    with ProcessPoolExecutor(5) as ex:
        X = {n: torch.tensor(np.stack(list(ex.map(feats, L, chunksize=64)))) for n, L in dict(train=train, hook=hook, **ev).items()}
    Y = {n: torch.tensor([main(a) for a, _ in keys(L, km)]) for n, L in dict(train=train, **ev).items()}
    Y["hook"] = torch.tensor([main(h["key"]) for h in hook])
    old = {n: torch.tensor([int(b[0]) for _, b in keys(ev[n], km)]) for n in ev}
    sc = X["train"].flatten(0, 1).std(0) + 1e-3
    # 5-fold on training songs picks the penalty and the Hooktheory weight; validation then confirms.
    def learn(idx, l2, wh):
        w = torch.zeros(X["train"].shape[2], requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
        def f():
            opt.zero_grad()
            l = torch.nn.functional.cross_entropy(X["train"][idx] / sc @ w, Y["train"][idx]) + l2 * (w ** 2).sum()
            if wh:
                l = l + wh * torch.nn.functional.cross_entropy(X["hook"] / sc @ w, Y["hook"])
            l.backward()
            return l
        opt.step(f)
        return w.detach()
    hit = lambda w, n, i=slice(None): float(((X[n][i] / sc @ w).argmax(1) == Y[n][i]).float().mean())
    torch.manual_seed(0)
    fold, res = torch.randint(5, (len(train),)), {}
    for l2 in (1e-4, 1e-3, 1e-2):
        for wh in (0, .3):
            res[l2, wh] = np.mean([hit(learn(torch.where(fold != k)[0], l2, wh), "train", torch.where(fold == k)[0]) for k in range(5)])
    best = max(res, key=res.get)
    print("cross-validated on training songs", {k: round(float(v), 3) for k, v in res.items()}, "best", best)
    w = learn(torch.arange(len(train)), *best)
    for n in ev:
        print(n, "songs with the right main key: current", round(float((old[n] == Y[n]).float().mean()), 3), "| new", round(hit(w, n), 3))
    np.savez(ROOT / "auto_keyfinder.npz", w=w.numpy(), sc=sc.numpy())


if __name__ == "__main__":
    {"shifts": shifts, "fit": fit}[sys.argv[1]]()
