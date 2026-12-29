"""The Key Judge on new singers with new songs, all six parts together. python tools/check_key.py [0 | 0,1,2 = seeds averaged]
simple = tune_key on the rounded notes, no training. same scale = right, or its relative major/minor (the same seven notes)."""
import json, pickle, sys
import numpy as np
import reader_data as RD
O = RD.R / "results/reader/key"; seeds = sys.argv[1] if len(sys.argv) > 1 else "0"; Z = [[r for f in range(6) for r in pickle.loads((O / f"test_{f}{q}.pkl").read_bytes())] for q in seeds.split(",")]; R = Z[0]; assert all([r["k"] for r in z] == [r["k"] for r in R] for z in Z)
for r, *q in zip(R, *Z): r["chance"] = np.mean([x["chance"] for x in q], 0)
out = {}; rng = np.random.default_rng(0); rel = lambda k: (k + 9) % 12 + 12 if k < 12 else (k - 12 + 3) % 12
for kind in ("real", "bad"):
    q = [r for r in R if r["kind"] == kind]; song = np.array([r["k"].split("_")[1] for r in q]); u = np.unique(song); i = rng.integers(0, len(u), (4000, len(u))); C = np.array([(song == a).sum() for a in u]); best = [int(r["chance"].argmax()) for r in q]; ok = lambda ks: np.array([r["y"][k] > 0 for r, k in zip(q, ks)], float); sc = lambda ks: np.array([r["y"][k] > 0 or r["y"][rel(k)] > 0 for r, k in zip(q, ks)], float); rule = [r["rule"] for r in q]; sim = [r["simple"] for r in q]
    def ci(d): S = np.array([d[song == a].sum() for a in u]); return (100 * np.percentile(S[i].sum(1) / C[i].sum(1), [50, 2.5, 97.5])).round(1).tolist()
    y = ok(best); p = np.array([r["chance"].max() for r in q]); rp = np.array([r["rule_p"] for r in q]); g = lambda p, y, t: [round(100 * float((p >= t).mean()), 1), round(100 * float(y[p >= t].mean()) if (p >= t).any() else 0., 1)]
    out[kind] = dict(hums=len(q), songs=len(u), exact={n: round(100 * float(ok(k).mean()), 1) for n, k in (("rules", rule), ("simple", sim), ("model", best))}, same_scale={n: round(100 * float(sc(k).mean()), 1) for n, k in (("rules", rule), ("simple", sim), ("model", best))}, gain_over_rules=ci(y - ok(rule)), gain_over_simple=ci(y - ok(sim)), brier=dict(rules=round(float(np.mean((rp - ok(rule)) ** 2)), 3), model=round(float(np.mean((p - y) ** 2)), 3)), sure_share_and_right={str(t): dict(rules=g(rp, ok(rule), t), model=g(p, y, t)) for t in (.6, .7, .8, .9)})
(O / ("summary.json" if seeds == "0" else f"summary_{seeds.replace(chr(44), chr(95))}.json")).write_text(json.dumps(out, indent=1)); [print(k, a, b) for k, v in out.items() for a, b in v.items()]
