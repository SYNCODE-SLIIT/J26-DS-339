"""Do better note starts give better chords? Training songs and dev songs, singers never heard by the model. python tools/check_reader_chords.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import evidence_notes as N, gate_confidence_chords as G
from bpdr_sts import hum_tune as HT, hum_reader as H
OLD = HT.hum_notes
def one(a):
    k, b = a; out = {}
    for n, f in (("rules", OLD), ("reader", lambda t, f0, v, e: H.with_pitch(b, t, f0, v, e))):
        HT.hum_notes = f
        for r in G.one((k, "")): out.setdefault(r[1], {})[n] = (r[2]["rules"], r[2]["key_true"])
    return k, out
if __name__ == "__main__":
    from reader_notes import make
    B = make(); ks = [k for q in ("train", "dev") for k in N.clips(q) if k in B]
    with ProcessPoolExecutor(6) as ex: L = list(ex.map(one, [(k, B[k]["bounds"]) for k in ks], chunksize=3))
    rng = np.random.default_rng(2); res = {}
    for s in G.SC:
        q = [(k.split("_")[1], o[s]) for k, o in L if s in o and len(o[s]) == 2]; u = sorted({a for a, _ in q}); g = np.array([[100 * (o["reader"][j][0] - o["rules"][j][0]) for j in range(2)] for _, o in q]); so = np.array([a for a, _ in q]); S = np.array([g[so == a].sum(0) for a in u]); C = np.array([(so == a).sum() for a in u]); i = rng.integers(0, len(u), (4000, len(u))); z = np.percentile(S[i].sum(1) / C[i].sum(1)[:, None], [50, 2.5, 97.5], axis=0).round(1)
        res[s] = dict(hums=len(q), **{n: [round(100 * float(np.mean([o[n][j][0] for _, o in q])), 1) for j in range(2)] for n in ("rules", "reader")}, gain=z[:, 0].tolist(), columns="as is, with the true key"); print(s, res[s])
    (N.R / "results/reader/loso/chords.json").write_text(json.dumps(res, indent=1))
