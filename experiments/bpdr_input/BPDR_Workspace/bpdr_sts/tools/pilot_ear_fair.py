"""Fairer simple editor for pilot_ear.py: the person judges and fixes every note against the WHOLE tune, not only the note before it. No belief, no spreading. Same start, ears, rounds."""
import json
import numpy as np
from bpdr_sts.full_speed import full_speed; full_speed()
import pilot_listen as PL, pilot_ear as PE, teacher_small as TS
old = {(o["k"], o["ear"], o["way"]): o for g in range(3) for o in json.loads((PL.OUT / f"ear_{g}.json").read_text())}; out, rng = {}, np.random.default_rng(0)
for ear, (hit, exact) in PE.EARS.items():
    D = []; ks = []
    for k, N, y0, y in PL.cases():
        c, on, du = np.array([x["cents"] for x in N]), np.array([x["on"] for x in N]), np.array([x["off"] - x["on"] for x in N]); n = len(c); T = PE.Tunes(c, on, du, np.random.default_rng([7, *k.encode()]), y0); [T.sweep() for _ in range(5)]; start = T.best()[0]; true = y0 + np.where(y != 99, y, 0); R = []
        for rep in range(20):
            L = np.random.default_rng([9, rep, *k.encode()]); cur = start.copy(); at = 0; r = [TS.right(y, cur - y0)]; d = cur - true; u, q = np.unique(d, return_counts=True); want = true + u[q.argmax()]
            for _ in range(10):
                for j in [*range(at, n), *range(at)]:
                    if L.random() < (hit if cur[j] != want[j] else PE.FALSE): cur[j] = want[j] if L.random() < exact else want[j] + L.choice([-2, -1, 1, 2], p=[.1, .4, .4, .1]); at = (j + 1) % n; break
                r.append(TS.right(y, cur - y0))
            R.append(r)
        D.append(np.mean(R, 0)); ks.append(k)
    D = np.array(D); ix = rng.integers(0, len(ks), (4000, len(ks))); out[ear] = dict(editor=[round(100 * float(D[:, s].mean()), 1) for s in PE.ASK])
    for s in (3, 6, 10): d = np.array([old[k, ear, "spread+quiet"][str(s)] for k in ks]) - D[:, s]; out[ear][f"ours_minus_editor_{s}"] = (100 * np.r_[d.mean(), np.percentile(d[ix].mean(1), [2.5, 97.5])]).round(1).tolist()
    print(ear, out[ear], flush=True)
(PL.OUT / "ear_fair.json").write_text(json.dumps(out, indent=1))
