"""Best of three when the user may choose per section instead of per song.  python -m p5a.suggest_sections val|test [voice]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import RUNS
from .metrics import bootstrap
from .suggest import CFG, init, load, loops, moves, suggest

SECT = (4, 8, 16, 10 ** 6)  # bars


def job(a):
    q, e, c, other, seed = a
    s, k = suggest(q, e["pos"], *c), int(np.random.default_rng(seed).integers(8, max(9, len(q) - 8)))
    r = np.argsort(-q, 1)
    C = {"ours": s, "2nd and 3rd best": [s[0], r[:, 1], r[:, 2]], "pop loops": s[:1] + loops(e), "moved": s[:1] + [np.roll(p, k) for p in s[1:]],
         "another song": s[:1] + [np.resize(p, len(q)) for p in suggest(*other, *c)[1:]]}
    m, bar, out = e["eval"], np.cumsum(e["pos"] == 0), {}
    for n, P in C.items():
        H = np.array([(p == e["y"]) & m for p in P])
        out[n] = {f"b{b}": float(sum(H[:, bar // b == i].sum(1).max() for i in np.unique(bar // b))) for b in SECT} | {"n": float(m.sum())}
    return out


if __name__ == "__main__":
    t, voice = sys.argv[1], len(sys.argv) > 2
    Q, E = load(t, voice)
    c, n = tuple(json.loads(CFG.read_text())[k] for k in "dlm"), len(E)
    with ProcessPoolExecutor(3, initializer=init, initargs=(moves(),)) as ex:
        R = list(ex.map(job, [(Q[i], E[i], c, (Q[(i + 37) % n], E[(i + 37) % n]["pos"]), i) for i in range(n)], chunksize=4))
    out = {}
    for b in SECT:
        S = {k: [r[k] for r in R] for k in R[0]}
        out[b] = {k: [round(100 * sum(s[f"b{b}"] for s in v) / sum(s["n"] for s in v), 1)] + [round(100 * float(x), 1) for x in bootstrap(S["ours"], v, key=(f"b{b}", "n"))] for k, v in S.items()}
        print(t, "voice" if voice else "", f"choice every {b} bars" if b < 1000 else "one choice per song", "(best of 3, interval of ours minus this)", out[b])
    (RUNS / f"auto/R06/suggest_sections_{t}{'_voice' if voice else ''}.json").write_text(json.dumps(out, indent=1))
