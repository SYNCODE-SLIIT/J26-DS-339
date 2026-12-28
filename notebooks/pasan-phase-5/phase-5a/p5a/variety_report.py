"""Common chords count less: in training (J_cw25, J_cw50) or only when predicting (`freq s`).  python -m p5a.variety_report val|test [MODEL...]"""
import json
import pickle
import sys

import numpy as np

from .auto import AUTO, evals
from .balance import adjust
from .config import RUNS
from .metrics import bootstrap
from .sequence import judge
from .theory_check import g

if __name__ == "__main__":
    t, names = sys.argv[1], sys.argv[2:] or ["J_long", "J_cw25", "J_cw50"]
    E = evals()[t]
    A = {n: pickle.loads((AUTO / f"R06/avg_{n}.pkl").read_bytes())[t] for n in {*names, "J_long", "BiLSTM"}}
    mix = lambda a: [(x + y) / 2 for x, y in zip(A[a], A["BiLSTM"])]
    Q = {n: A[n] for n in names} | {f"{n}+BiLSTM": mix(n) for n in names}
    Q |= {f"J_long+BiLSTM, freq {s}": [adjust(q, "freq", s) for q in mix("J_long")] for s in (.1, .2, .3, .4, .5)}
    Q |= {f"J_long, freq {s}": [adjust(q, "freq", s) for q in A["J_long"]] for s in (.2, .3, .4, .5)}
    out, keep = {}, {}
    for n, q in Q.items():
        keep[n], r = judge([x.argmax(1) for x in q], E)
        m = [e["eval"] for e in E]
        r["top3"] = round(100 * sum((np.argsort(-x[k], 1)[:, :3] == e["y"][k][:, None]).any(1).sum() for x, e, k in zip(q, E, m)) / sum(k.sum() for k in m), 2)
        ref = keep["J_long+BiLSTM" if "BiLSTM" in n else "J_long"] if ("J_long+BiLSTM" if "BiLSTM" in n else "J_long") in keep else None
        if ref:
            r |= {f"d_{k}": [round(100 * float(v), 2) for v in bootstrap(keep[n], ref, key=ab)] for k, ab in dict(exact=("hit", "n"), moves1=("ch1", "ch_n"), order=("ord", "ordn"), one_chord=("one", "song")).items()}
        out[n] = {k: float(v) if np.isscalar(v) else v for k, v in r.items()}
        print(t, n, out[n], flush=True)
    (RUNS / f"auto/R06/variety_{t}.json").write_text(json.dumps(out, indent=1))
