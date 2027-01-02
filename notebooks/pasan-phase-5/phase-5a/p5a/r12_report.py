"""R12 report: half-bar models against R06 J_long.  python -m p5a.r12_report [check]   (after `auto test R12 J_half J_half_rep J_half_tempo`)
Rule fixed before training: seed average at least +0.5 points on validation over J_long, interval above 0, test not worse.
J_half_rep and J_half_tempo are also compared with J_half, which shows what the repeats or the tempo add."""
import json
import pickle
import sys

import numpy as np
import torch

from .auto import AUTO, CKPT, MODELS, corpus, evals, make
from .config import RUNS
from .metrics import bootstrap, song_stats, summarize
from .tempo_check import EDGES, NAMES, unit_ids
from .train import predict

CHECK = "check" in sys.argv
NEW = ["J_cw25", "J_key"] if CHECK else ["J_half", "J_half_rep", "J_half_tempo"]
RUN = "R06" if CHECK else "R12"
SETS = ("val", "test", "val_melkey", "test_melkey")


def merged(q, pos):
    """The old model forced to one prediction per half bar: probabilities averaged, no training."""
    g = unit_ids(pos, 2)
    g = np.cumsum(np.r_[0, np.diff(g) != 0])
    return (np.stack([np.bincount(g, q[:, c]) for c in range(84)], 1) / np.bincount(g)[:, None])[g]


def wrong_repeats(E, name="J_half_rep"):
    """J_half_rep with its repeats linked to the wrong bars. If the score does not fall, the model does not use them."""
    out = {}
    for s in ("val", "test"):
        c, tot = corpus(E[s], MODELS[name]["L"]), 0
        for k in range(3):
            m = make(name)
            m.load_state_dict(torch.load(CKPT / f"auto/R12/{name}@s{k}.pt", weights_only=False)["model"])
            m.scramble = True
            q = [np.exp(l) / 3 for _, l in predict(m, c)]
            tot = q if k == 0 else [a + b for a, b in zip(tot, q)]
        out[s] = tot
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    E, S = evals(), pickle.loads((AUTO / "songs.pkl").read_bytes())
    load = lambda run, n: pickle.loads((AUTO / run / f"avg_{n}.pkl").read_bytes())
    P = {"J_long": load("R06", "J_long"), **{n: load(RUN, n) for n in NEW}}
    bi = load("R06", "BiLSTM")
    if not CHECK:
        P["J_half_rep, wrong repeats"] = wrong_repeats(E)
    out = {}
    for s in SETS:
        Q = {n: p[s] for n, p in P.items() if s in p}
        Q["J_long merged to half bars"] = [merged(q, e["pos"]) for q, e in zip(Q["J_long"], E[s])]
        Q.update({f"{n}+BiLSTM": [(a + b) / 2 for a, b in zip(P[n][s], bi[s])] for n in ["J_long", *NEW]})
        tempo = np.digitize([float(S[e["id"]]["stats"]["bpm"]) for e in E[s]], EDGES) - 1
        St = {}
        print("==", s)
        for n, L in Q.items():
            st, share, ch = [], [], np.zeros((5, 3))
            for q, e, g in zip(L, E[s], tempo):
                p, m, y = q.argmax(1), e["eval"], e["y"]
                st.append(song_stats(p, y, m, np.log(q + 1e-12)))
                share.append(np.bincount(p[m]).max() / m.sum())
                ok = m[1:] & m[:-1]
                ch[g] += [(ok & (p[1:] != p[:-1])).sum(), (ok & (y[1:] != y[:-1])).sum(), ok.sum()]
            St[n] = [x[0] for x in st]
            r = summarize(*zip(*st))
            o = dict(acc=100 * r["acc"], root=100 * r["root"], change_f1=100 * r["change_f1"], nll=r["nll"], one_chord_songs=100 * float(np.mean(np.array(share) > .5)),
                     changes_per_bar=dict(zip(NAMES, (4 * ch[:, 0] / ch[:, 2]).tolist())), real_changes_per_bar=dict(zip(NAMES, (4 * ch[:, 1] / ch[:, 2]).tolist())))
            for t, base in (("minus_J_long", "J_long+BiLSTM" if n.endswith("+BiLSTM") else "J_long"), ("minus_J_half", "J_half")):
                if base in St and base != n and not (t == "minus_J_half" and n.endswith("+BiLSTM")):
                    o[t] = [o["acc"] - out[f"{base}|{s}"]["acc"], *(100 * np.array(bootstrap(St[n], St[base]))).tolist()]
            out[f"{n}|{s}"] = o
            print(f"{n:28s}", {k: [round(x, 2) for x in (v.values() if isinstance(v, dict) else v)] if not isinstance(v, float) else round(v, 2) for k, v in o.items() if k != "real_changes_per_bar"})
        print("real changes per bar by tempo", [round(x, 2) for x in o["real_changes_per_bar"].values()])
    if not CHECK:
        seeds = {n: [json.loads((RUNS / f"auto/{r}/{n}@s{k}.json").read_text())["result"]["acc"] for k in range(3)] for r, n in [("R06", "J_long")] + [("R12", n) for n in NEW]}
        out["validation_by_seed"] = seeds
        for n in NEW:
            d = out[f"{n}|val"]["minus_J_long"]
            print(n, "seeds", np.round(100 * np.array(seeds[n]), 2), "passes the rule:", d[0] >= .5 and d[1] > 0 and out[f"{n}|test"]["minus_J_long"][0] >= 0)
        (RUNS / "auto/R12/report.json").write_text(json.dumps(out, indent=1))
