"""R13: do more songs or cleaner melodies help?
python -m p5a.r13 prep      once after `auto build R13`: melody rating of every training song, writes store/melody_bad.npy
python -m p5a.r13 report    after `auto test R13 J_all J_clean J_random`, writes runs/auto/R13/report.json

J_all     every new song
J_clean   without the worst fifth by melody (p5a.melody_check) of the new songs used in each training stage
J_random  without the same number of random songs per stage; another draw for every seed
Rules fixed before training, on validation with three seeds averaged: at least +0.3 points and the interval above 0.
More songs: J_all against R06 J_long. Cleaner songs: J_clean against J_random. To become the new best model, test must not be worse either."""
import csv
import json
import pickle
import sys

import numpy as np

from .config import RUNS


def kept(w, mode, seed, medium):
    """Which windows (start, song) of the new songs stay. `medium`: songs used in the second stage.
    random = the same ratings shuffled among songs of the same kind, so every stage loses exactly as many songs as with `clean`."""
    from .auto import STORE
    bad = np.load(STORE / "melody_bad.npy")
    used = np.unique(w[:, 1])
    cut = np.nanquantile(bad[used], .8)
    if mode == "random":
        rng, bad = np.random.default_rng(1000 + seed), bad.copy()
        has = np.zeros(len(bad), bool)
        has[medium] = True
        rated = np.isfinite(bad)
        for k in (has & rated, ~has & rated & np.isin(np.arange(len(bad)), np.load(STORE / "loose_songs.npy"))):
            i = np.flatnonzero(k)
            bad[i] = bad[rng.permutation(i)]
    return ~(bad[w[:, 1]] >= cut)


def prep():
    from .auto import AUTO, SPLIT, STORE, norm
    from .melody_check import SIGNS, ranks
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    S = [S[i] for i in json.loads((AUTO / "R13/snapshot_ids.json").read_text())]
    sp = json.loads(SPLIT.read_text())
    held = [s for s in S if s["id"] in set(sp["test"]) | set(sp["val"])]
    ha, ht = {norm(s["artist"]) for s in held}, {norm(s["title"]) for s in held}
    train = [s for s in S if norm(s["artist"]) not in ha and norm(s["title"]) not in ht]
    z = np.load(STORE / "index.npz")
    assert [len(s["pos"]) for s in train] == np.diff(z["off"])[:len(train)].tolist() and (z["source"] == 0).sum() == len(train), "songs do not line up with the store"
    A = [r for r in csv.DictReader((RUNS / "auto/melody_check_songs.csv").open()) if r["disagree"]]
    bad = dict(zip([r["id"] for r in A], ranks(np.mean([ranks([float(r[k]) for r in A]) for k in SIGNS], 0))))
    out = np.full(len(z["source"]), np.nan)
    out[:len(train)] = [bad.get(s["id"], np.nan) for s in train]
    np.save(STORE / "melody_bad.npy", out)
    u = np.unique(z["loose"][:, 1])
    np.save(STORE / "loose_songs.npy", u[z["source"][u] == 0])
    print(len(train), "training songs,", int(np.isfinite(out).sum()), "with a melody rating")


def report():
    from .auto import AUTO, evals
    from .metrics import bootstrap, song_stats, summarize
    E, S = evals(), pickle.loads((AUTO / "songs.pkl").read_bytes())
    load = lambda run, n: pickle.loads((AUTO / run / f"avg_{n}.pkl").read_bytes())
    new = ["J_all", "J_clean", "J_random"]
    P, bi = {"J_long (R06)": load("R06", "J_long"), **{n: load("R13", n) for n in new}}, load("R06", "BiLSTM")
    good = {"Pop", "Indie & Alternative", "Folk & Acoustic", "Country", "Rock", "Latin", "Christian & Gospel"}
    out = {}
    for s in ("val", "test", "val_melkey", "test_melkey"):
        print("==", s)
        Q = {n: p[s] for n, p in P.items()}
        Q.update({f"{n}+BiLSTM": [(a + b) / 2 for a, b in zip(p[s], bi[s])] for n, p in P.items()})
        g = np.array([S[e["id"]]["primary_genre"] in good for e in E[s]])
        St = {}
        for n, L in Q.items():
            st = [song_stats(q.argmax(1), e["y"], e["eval"], np.log(q + 1e-12)) for q, e in zip(L, E[s])]
            share = [np.bincount(q.argmax(1)[e["eval"]]).max() / e["eval"].sum() for q, e in zip(L, E[s])]
            St[n], r = [x[0] for x in st], summarize(*zip(*st))
            acc = lambda k: 100 * sum(x["hit"] for x, i in zip(St[n], k) if i) / sum(x["n"] for x, i in zip(St[n], k) if i)
            o = dict(acc=100 * r["acc"], root=100 * r["root"], change_f1=100 * r["change_f1"], nll=r["nll"], one_chord_songs=100 * float(np.mean(np.array(share) > .5)), better_genres=acc(g), other_genres=acc(~g))
            mix = "+BiLSTM" if n.endswith("+BiLSTM") else ""
            for b in ("J_long (R06)", "J_random"):
                if b + mix in St and b + mix != n:
                    o["minus " + b] = [o["acc"] - out[f"{b}{mix}|{s}"]["acc"], *(100 * np.array(bootstrap(St[n], St[b + mix]))).tolist()]
            out[f"{n}|{s}"] = o
        for m in ("", "+BiLSTM"):  # J_random is scored after J_clean, so this pair is added here
            out[f"J_clean{m}|{s}"]["minus J_random"] = [out[f"J_clean{m}|{s}"]["acc"] - out[f"J_random{m}|{s}"]["acc"], *(100 * np.array(bootstrap(St["J_clean" + m], St["J_random" + m]))).tolist()]
        for n in Q:
            print(f"{n:22s}", {k: [round(x, 2) for x in v] if isinstance(v, list) else round(v, 2) for k, v in out[f"{n}|{s}"].items()})
        print("songs in better / other genres", int(g.sum()), int((~g).sum()))
    sd = {n: [json.loads((RUNS / f"auto/{r}/{n}@s{k}.json").read_text())["result"]["acc"] for k in range(3)] for r, n in [("R06", "J_long")] + [("R13", n) for n in new]}
    out["validation_by_seed"] = sd
    print({n: np.round(100 * np.array(v), 2).tolist() for n, v in sd.items()})
    for t, a, b in (("more songs", "J_all", "minus J_long (R06)"), ("cleaner songs", "J_clean", "minus J_random")):
        d = out[f"{a}|val"][b]
        print(t, "help by the rule:", d[0] >= .3 and d[1] > 0, "| test difference", np.round(out[f"{a}|test"][b], 2))
    (RUNS / "auto/R13/report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    dict(prep=prep, report=report)[sys.argv[1]]()
