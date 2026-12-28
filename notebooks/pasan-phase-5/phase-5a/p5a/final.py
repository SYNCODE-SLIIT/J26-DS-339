"""One-time test evaluation. Refuses to run twice."""
import json

import numpy as np
import torch

from .baselines import HMM, Majority
from .build import build
from .config import CKPT, RUNS
from .dataset import Corpus
from .experiments import config
from .metrics import bootstrap, song_stats, summarize
from .models import NoteEncDec
from .train import DEV, make_model, predict, score

CANDIDATES = ["J_all", "J_ft", "F_ft_masked"]


def names(n):
    return [n, f"{n}@s1", f"{n}@s2"]


def val_mean(n):
    return float(np.mean([json.loads((RUNS / f"{x}.json").read_text())["result"]["acc"] for x in names(n)]))


def load(name):
    m = make_model(**config(name)["model"])
    m.load_state_dict(torch.load(CKPT / f"{name}.pt", weights_only=False)["model"])
    return m


def average(outs):
    r = []
    for o in zip(*outs):
        lp = np.logaddexp.reduce([x[1] for x in o], axis=0) - np.log(len(o))
        r.append((lp.argmax(1), lp))
    return r


def main():
    out = RUNS / "TEST.json"
    if out.exists():
        raise SystemExit("The test split has already been scored; see runs/TEST.json")
    D = build()
    songs = [p for p in D["vocal"]["test"] if p["eval"].any()]
    mk = [p for p in D["melkey"]["test"] if p["eval"].any()]
    te = Corpus(songs, hop=32, level="loose", train=False)
    tk = Corpus(mk, hop=32, level="loose", train=False)
    vals = {n: val_mean(n) for n in CANDIDATES}
    best = max(vals, key=vals.get)
    print("validation means", vals, "->", best)
    R, S = {}, {}

    def put(tag, o, sg=songs):
        R[tag], S[tag] = score(o, sg)
        print(tag, {k: round(R[tag][k], 3) for k in ("acc", "root", "func", "macro_f1", "change_f1", "change_f1_random", "nll")}, flush=True)

    for n, m in (("majority", Majority()), ("hmm", HMM(0.5))):
        m.fit(D["vocal"]["train"])
        put(n, [m.predict(p) for p in songs])
    for n in dict.fromkeys(["A_old", "base", "E_masked", best]):
        outs = []
        for x in names(n):
            m = load(x)
            outs.append(predict(m, te))
            put(x, outs[-1])
            if x == n and n == best:
                put("shuffled", predict(m, te, shuffle=True))
                put("melody_key", predict(m, tk), mk)
        if n == best:
            put("ensemble", average(outs))
            final = outs[0]
    # Seeds are pooled per song, so the interval reflects songs rather than one lucky seed.
    pool = lambda n: [{k: sum(s[k] for s in t) for k in ("hit", "n")} for t in zip(*[S[x] for x in names(n)])]
    three = lambda n: [{k: 3 * s[k] for k in ("hit", "n")} for s in S[n]]
    ci = {f"{a} - {b}": bootstrap(pool(a), three(b) if b == "hmm" else pool(b)).tolist()
          for a, b in (("base", "A_old"), (best, "E_masked"), (best, "base"), (best, "hmm"))}
    G = {}
    for p, s in zip(songs, S[best]):
        G.setdefault(p["primary"], []).append(s)
    genre = {g: dict(acc=sum(s["hit"] for s in v) / sum(s["n"] for s in v), songs=len(v)) for g, v in G.items()}
    out.write_text(json.dumps(dict(finalist=best, val=vals, results=R, ci=ci, genre=genre)))
    print("CI", ci)
    print("genre", {g: (round(v["acc"], 3), v["songs"]) for g, v in sorted(genre.items())})
    np.savez_compressed(RUNS / "test_predictions.npz", **{p["id"]: o[0] for p, o in zip(songs, final)})


if __name__ == "__main__":
    main()
