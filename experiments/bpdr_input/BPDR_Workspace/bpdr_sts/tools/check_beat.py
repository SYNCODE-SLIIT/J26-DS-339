"""The Beat Judge on new singers with new songs, all six parts together. python tools/check_beat.py"""
import json, pickle
import numpy as np
import reader_data as RD
import sys
O = RD.R / "results/reader" / (sys.argv[1] if len(sys.argv) > 1 else "beat"); R = [dict(r, fold=f) for f in range(6) for r in pickle.loads((O / f"test_{f}0.pkl").read_bytes())]; from bpdr_sts import beat_judge as B
D = {r["k"]: r for r in pickle.loads((RD.R / "results/reader/beat/tunes.pkl").read_bytes())}
for r in R: z = D[r["k"]]; i, r["p"], _ = B.together(r["chance"], z["A"], np.array([n["on"] for n in z["notes"]])); r["right"] = float(z["q"][i]); r["pick"] = i
y = np.array([r["right"] >= .7 for r in R], float); b = np.array([r["rule"] >= .7 for r in R], float); p = np.array([r["p"] for r in R]); fo = np.array([r["fold"] for r in R]); song = np.array([r["k"].split("_")[1] for r in R]); st = np.array([r["start"] == 0 for r in R]); u = np.unique(song); rng = np.random.default_rng(0); i = rng.integers(0, len(u), (4000, len(u))); C = np.array([(song == q).sum() for q in u])
def ci(d): S = np.array([d[song == q].sum() for q in u]); return (100 * np.percentile(S[i].sum(1) / C[i].sum(1), [50, 2.5, 97.5])).round(1).tolist()
out = dict(hums=len(R), songs=len(u), rules=round(100 * b.mean(), 1), model=round(100 * y.mean(), 1), gain=ci(y - b), by_singer={RD.WHO[f]: [int((fo == f).sum()), round(100 * b[fo == f].mean(), 1), round(100 * y[fo == f].mean(), 1)] for f in range(6)}, starts_on_beat_1=[int(st.sum()), round(100 * b[st].mean(), 1), round(100 * y[st].mean(), 1)], does_not=[int((~st).sum()), round(100 * b[~st].mean(), 1), round(100 * y[~st].mean(), 1)], brier=round(float(np.mean((p - y) ** 2)), 3), says_and_is={f"{a}-{a + 20}%": [int(((p >= a / 100) & (p < (a + 20) / 100 + (a == 80))).sum()), round(100 * float(y[(p >= a / 100) & (p < (a + 20) / 100 + (a == 80))].mean() if ((p >= a / 100) & (p < (a + 20) / 100 + (a == 80))).any() else 0), 1)] for a in (0, 20, 40, 60, 80)}, sure={str(t): [round(100 * float((p >= t).mean()), 1), round(100 * float(y[p >= t].mean() if (p >= t).any() else 0), 1)] for t in (.5, .6, .7, .8, .9)})
(O / "summary.json").write_text(json.dumps(out, indent=1)); [print(a, v) for a, v in out.items()]
