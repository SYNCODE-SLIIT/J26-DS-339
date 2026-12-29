"""Today's rules against the published corrected labels, whole recordings, real hums. python tools/check_rules_published.py dev|train"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import evidence_notes as N, reader_labels as L
from check_note_finding import f1
E = N.E
def one(k):
    from bpdr_sts.hum_tune import hum_notes, read_hum, HumError
    T = L.truth(k)
    if T is None: return None
    t, f, v, en = E.f0_of(k); H = hum_notes(t, f, v, en)
    try: r = read_hum(H)
    except HumError: return None
    on = np.array([h["on"] for h in H]); p = np.array([n["midi"] for n in r["versions"]["song"]], float); near = np.abs(T[:, None, 0] - on[None]); i = near.argmin(1); d = (on[i] - T[:, 0])[near.min(1) < .15]; out = {f"{ms} ms{x}": f1(T[:, 0], T[:, 2], on, p, ms / 1000, o) for ms in (50, 100) for x, o in (("", 0), (" any octave", 1))}; out["start only 50 ms"] = f1(T[:, 0], 0 * T[:, 0], on, 0 * on, .05)
    for s in (-.03, -.02, -.01, .01, .02, .03): out[f"shift {int(s * 1000)}"] = f1(T[:, 0], T[:, 2], on + s, p, .05, 1)
    return out, d, len(T), len(H), k
if __name__ == "__main__":
    part = sys.argv[1]; ks = N.clips(part); full = [k for k in ks if k in L.names()]
    with ProcessPoolExecutor(5) as ex: R = [r for r in ex.map(one, full, chunksize=3) if r]
    d = np.concatenate([r[1] for r in R]); res = dict(recordings=len(R), of=len(ks), true_notes=sum(r[2] for r in R), written=sum(r[3] for r in R), start_error_ms=dict(median=round(1000 * float(np.median(d)), 1), p10_p90=(1000 * np.percentile(d, [10, 90])).round().tolist()), **{n: np.round(100 * np.mean([r[0][n] for r in R], 0), 1).tolist() for n in R[0][0]}); (N.OUT / f"rules_published_{part}.json").write_text(json.dumps(res, indent=1)); [print(a, b) for a, b in res.items()]
