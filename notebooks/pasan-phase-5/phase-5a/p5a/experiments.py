"""Every run is one entry in CONFIGS. `python -m p5a.experiments name1 name2` trains those not yet finished."""
import json
import sys

import numpy as np
import torch

from .build import build
from .config import CKPT, RUNS
from .dataset import Corpus
from .train import fit, make_model, predict, score

BASE = dict(data="vocal", level="medium", L=64, model={}, fit={}, init=None, frac=1.0, seed=0)
C = {
    # reference
    "base": {},
    # A dataset
    "A_old": dict(data="old", level="loose"),
    # B cleaning (training windows only)
    "B_loose": dict(level="loose"), "B_strict": dict(level="strict"),
    # C context
    "C_8bar": dict(L=32), "C_32bar": dict(L=128),
    # D melody
    "D_fill": dict(data="fill"),
    # E architecture and loss
    "E_perbeat": dict(model=dict(layers=0, conv=False)),
    "E_note_plain": dict(model=dict(kind="note", temporal=False)),
    "E_note_temporal": dict(model=dict(kind="note", temporal=True)),
    "E_crf": dict(fit=dict(crf=True)),
    "E_masked": dict(model=dict(masked=True)),
    "E_small": dict(model=dict(d=96, h=4, layers=2)),
    "E_classweight": dict(fit=dict(class_weight=0.5)),
    # F pretraining on human annotations
    "F_pre": dict(data="hook", level="loose", fit=dict(epochs=12)),
    "F_ft": dict(init="F_pre", fit=dict(lr=2e-4)),
    "F_pre_masked": dict(data="hook", level="loose", model=dict(masked=True), fit=dict(epochs=12, per_epoch=20000)),
    "F_ft_masked": dict(init="F_pre_masked", model=dict(masked=True), fit=dict(lr=2e-4)),
    "F_ft_crf": dict(init="F_pre", fit=dict(lr=2e-4, crf=True)),
    # G genre
    "G_add": dict(model=dict(genre="add")), "G_film": dict(model=dict(genre="film")),
    "G_ft_film": dict(init="F_pre", model=dict(genre="film"), fit=dict(lr=2e-4)),
    # H amount of data
    # Round 2: every round-1 model overfitted within 2-8 epochs, so test regularisation and extra data
    "R_masked_small": dict(model=dict(masked=True, d=96, h=4, layers=2)),
    "R_masked_drop": dict(model=dict(masked=True, drop=0.4), fit=dict(smooth=0.1, wd=0.1)),
    "R_masked_loose": dict(level="loose", model=dict(masked=True, drop=0.4), fit=dict(smooth=0.1, wd=0.1)),
    "R_masked_fill": dict(data="fill", model=dict(masked=True)),
    "R_masked_genre": dict(model=dict(masked=True, genre="add")),
    # joint training; new songs are repeated so each source supplies a similar number of windows
    "J_hook": dict(mix={"hook": 1}, repeat=3, level="loose", model=dict(masked=True), fit=dict(per_epoch=20000)),
    "J_all": dict(mix={"hook": 1, "old": 1}, repeat=3, level="loose", model=dict(masked=True), fit=dict(per_epoch=20000)),
    "J_old": dict(mix={"old": 1}, repeat=1, level="loose", model=dict(masked=True), fit=dict(per_epoch=20000)),
    "J_ft": dict(init="J_all", model=dict(masked=True), fit=dict(lr=2e-4)),
    "H_25": dict(frac=0.25), "H_50": dict(frac=0.5),
}


def config(name):
    """`name@s2` is the same configuration with seed 2."""
    n, _, s = name.partition("@s")
    c = {**BASE, **C[n]}
    if s:
        c["seed"] = int(s)
    return c


def val_corpus(D, data, L):
    return Corpus([p for p in D[data]["val"] if p["eval"].any()], L=L, hop=L // 2, level="loose", train=False)


def run(name, D):
    c = config(name)
    songs = D[c["data"]]["train"]
    if c["frac"] < 1:
        k = np.random.default_rng(100 + c["seed"]).permutation(len(songs))[: int(len(songs) * c["frac"])]
        songs = [songs[i] for i in k]
    if c.get("mix"):
        songs = songs * c["repeat"] + [p for m in c["mix"] for p in D[m]["train"]]
    L = c["L"]
    tr = Corpus(songs, L=L, hop=16, level=c["level"])
    va = val_corpus(D, c["data"], L)
    torch.manual_seed(c["seed"])
    model = make_model(**c["model"])
    init = torch.load(CKPT / f"{c['init']}.pt", weights_only=False)["model"] if c["init"] else None
    kw = {**dict(epochs=14, patience=4, bs=64 * 64 // L), **c["fit"]}
    model, crf, r, S, h = fit(name, tr, va, model, seed=c["seed"], init=init, **kw)
    extra = {}

    def add(tag, corpus, **pk):
        if type(model).__name__ == "NoteEncDec" and corpus.rel is None:
            corpus.note_table(next(model.parameters()).device)
        x, s = score(predict(model, corpus, crf=crf, **pk), corpus.songs)
        extra[tag] = dict(result=x, songs=[{k: float(v) for k, v in z.items()} for z in s])

    add("shuffled", va, shuffle=True)
    for other in ("vocal", "melkey", "old", "hook"):
        if other != c["data"]:
            add(other, val_corpus(D, other, L))
    if c["model"].get("masked"):
        for s in (4, 8):
            add(f"steps{s}", va, steps=s)
    if c["model"].get("genre"):
        add("null_genre", va, genre=torch.zeros(14))
    p = RUNS / f"{name}.json"
    j = json.loads(p.read_text())
    j.update(config=c, extra=extra, train_songs=len(set(tr.sid.tolist())))
    p.write_text(json.dumps(j))
    f = lambda x: " ".join(f"{k}={x[k]:.3f}" for k in ("acc", "root", "func", "macro_f1", "change_f1", "nll"))
    print(f"{name:16s} ep{r['epoch']:2d} {r['secs']}s win={len(tr)} {f(r)} | " +
          " ".join(f"{k}:{v['result']['acc']:.3f}" for k, v in extra.items()), flush=True)


if __name__ == "__main__":
    D = build()
    for n in sys.argv[1:]:
        p = RUNS / f"{n}.json"
        if p.exists() and "extra" in json.loads(p.read_text()):
            continue
        run(n, D)
