"""More intervals from the saved answers of design 1 (no training). python tools/check_evidence_more.py"""
import json
import numpy as np
import evidence_notes as N
Z = {(a, s): np.load(N.OUT / f"dev_{a}{s}.npz") for a in "ABC" for s in range(3)}; z = Z["C", 0]; k = z["k"] > 0; y, song, sc = z["y"][k], z["song"][k], z["scen"][k]; u = np.unique(song); pick = np.random.default_rng(4).integers(0, len(u), (5000, len(u))); E = {"simple": (z["simple"][k] - y) ** 2, **{a: np.mean([(Z[a, s]["model"][k] - y) ** 2 for s in range(3)], 0) for a in "ABC"}}; R = {}
for s in ("as_recorded", "mild", "bad", "awful", "half_read", "all"):
    m = np.ones(len(y), bool) if s == "all" else sc == s; n = np.array([(m & (song == q)).sum() for q in u]); R[s] = {}
    for a, b in (("simple", "A"), ("simple", "B"), ("simple", "C"), ("A", "B"), ("A", "C")): d = np.array([(E[a] - E[b])[m & (song == q)].sum() for q in u]); R[s][f"{b} better than {a}"] = np.percentile(d[pick].sum(1) / n[pick].sum(1), [50, 2.5, 97.5]).round(4).tolist()
    print(s, R[s])
(N.OUT / "result_design1_more.json").write_text(json.dumps(R, indent=1))
