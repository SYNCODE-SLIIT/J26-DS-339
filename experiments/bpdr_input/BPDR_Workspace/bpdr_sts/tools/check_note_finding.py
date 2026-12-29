"""How well does today's hum reader find the notes, by the usual measure (start within 50 or 100 ms, right semitone)? Real hums, 45 dev songs, labelled part only. python tools/check_note_finding.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import evidence_notes as N
E = N.E
def f1(A, pa, B, pb, tol, any_octave=False):
    """precision, recall, F1. One written note may match one true note: start within tol, and less than half a semitone away."""
    d = pa[:, None] - pb[None]; d = (d + 6) % 12 - 6 if any_octave else d; ok = (np.abs(A[:, None] - B[None]) <= tol) & (np.abs(d) < .5); m = int((maximum_bipartite_matching(csr_matrix(ok), perm_type="column") >= 0).sum()); p, r = m / max(len(B), 1), m / len(A); return p, r, 2 * p * r / max(p + r, 1e-9)
def one(k):
    from bpdr_sts.hum_tune import hum_notes, read_hum, HumError
    t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k)
    if len(ref) < 4: return None
    end = max(b for _, b, _ in ref); H = hum_notes(t, f, v, en)
    try: r = read_hum(H)
    except HumError: return None
    A = np.array([a for a, _, _ in ref]); pa = np.round(np.array([p for _, _, p in ref]) / 100); j = [i for i, h in enumerate(H) if h["on"] < end]; B = np.array([H[i]["on"] for i in j]); out = {}
    for n in ("close", "clean", "song"):
        pb = np.array([r["versions"][n][i]["midi"] for i in j]) - 69.
        for tol in (.05, .1): out[f"{n} {int(tol * 1000)} ms"] = f1(A, pa, B, pb, tol)
        out[f"{n} 50 ms, any octave"] = f1(A, pa, B, pb, .05, True)
    out["start only 50 ms"] = f1(A, 0 * pa, B, 0 * B, .05); out["start only 100 ms"] = f1(A, 0 * pa, B, 0 * B, .1)
    return out
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = [r for r in ex.map(one, N.clips("dev")) if r]
    res = {n: np.round(100 * np.mean([r[n] for r in R], 0), 1).tolist() for n in R[0]}; res["hums"] = len(R); (N.OUT / "note_finding_dev.json").write_text(json.dumps(res, indent=1)); [print(a, b) for a, b in res.items()]
