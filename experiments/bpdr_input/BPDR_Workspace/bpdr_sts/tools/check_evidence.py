"""Judge the Melody Evidence Models on the 45 dev songs, by the rules in PLAN.md (written before training). python tools/check_evidence.py
Pass: C better than B with the 95% interval above zero in all 3 seeds, and C better than the simple method."""
import json
import numpy as np
import evidence_notes as N
Z = {(a, s): np.load(N.OUT / f"dev_{a}{s}.npz") for a in "ABC" for s in range(3)}; z = Z["C", 0]; k = z["k"] > 0; y, song, sc = z["y"][k], z["song"][k], z["scen"][k]; u = np.unique(song); rng = np.random.default_rng(4); pick = rng.integers(0, len(u), (5000, len(u)))
E = {"simple": (z["simple"][k] - y) ** 2, **{f"{a}{s}": (q["model"][k] - y) ** 2 for (a, s), q in Z.items()}}; assert all((q["y"][k] == y).all() for q in Z.values())
for a in "ABC": E[a] = np.mean([E[f"{a}{s}"] for s in range(3)], 0)
def gain(a, b, m):                                                     # how much lower the error of b is than that of a
    d = np.array([(E[a] - E[b])[m & (song == q)].sum() for q in u]); n = np.array([(m & (song == q)).sum() for q in u]); return np.percentile(d[pick].sum(1) / n[pick].sum(1), [50, 2.5, 97.5]).round(4).tolist()
R = dict(notes=int(k.sum()), kept_step={f"{a}{s}": int(q["kept"]) for (a, s), q in Z.items()}); allm = np.ones(len(y), bool)
for s in ("all", "as_recorded", "mild", "bad", "awful", "half_read"):
    m = allm if s == "all" else sc == s; R[s] = dict(right=round(float(y[m].mean()), 3), brier={n: round(float(E[n][m].mean()), 4) for n in ("simple", "A", "B", "C")}, C_over_B=gain("B", "C", m), C_over_simple=gain("simple", "C", m), B_over_A=gain("A", "B", m))
R["C_over_B_each_seed"] = [gain(f"B{s}", f"C{s}", allm) for s in range(3)]; R["C_over_simple_each_seed"] = [gain("simple", f"C{s}", allm) for s in range(3)]
def steps(q): G = q["steps"]; p, t = G[..., 0], G[..., 1]; return dict(pitch_order=round(float(np.mean(p[:, 2] > p[:, 0])), 2), length_order=round(float(np.mean(t[:, :, 2] > t[:, :, 0])), 2), pitch_unwanted=round(float(np.abs(p[:, :, 2] - p[:, :, 0]).mean() / np.abs(p[:, 2] - p[:, 0]).mean()), 2), length_unwanted=round(float(np.abs(t[:, 2] - t[:, 0]).mean() / np.abs(t[:, :, 2] - t[:, :, 0]).mean()), 2))
R["steps_on_two_unheard_people"] = {f"{a}{s}": steps(q) for (a, s), q in Z.items()}
R["passed"] = dict(pairs_help=all(g[1] > 0 for g in R["C_over_B_each_seed"]), beats_simple=R["all"]["C_over_simple"][1] > 0); (N.OUT / "result_design1.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R))
