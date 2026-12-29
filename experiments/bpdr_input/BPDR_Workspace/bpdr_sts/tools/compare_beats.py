"""Beat Judge versions compared on the same hums, paired by song (the rule is in PLAN.md). python tools/compare_beats.py beat:0 beat_v2:0 beat_v2:0,1,2
TAG:SEEDS; several seeds are averaged. Also: confidence corrected with the other singers' results only, and how often it is right for the surest part of the hums."""
import json, pickle, sys
import numpy as np
import reader_data as RD
from bpdr_sts import beat_judge as B
D = {r["k"]: r for r in pickle.loads((RD.R / "results/reader/beat/tunes.pkl").read_bytes())}
for r in D.values(): r.pop("F", None)

def table(arg):
    tag, seeds = arg.split(":"); out = {}
    for f in range(6):
        P = [{r["k"]: r for r in pickle.loads((RD.R / f"results/reader/{tag}/test_{f}{s}.pkl").read_bytes())} for s in seeds.split(",")]
        for k, r in P[0].items(): z = D[k]; i, p, _ = B.together(np.mean([q[k]["chance"] for q in P], 0), z["A"], np.array([n["on"] for n in z["notes"]])); out[k] = (float(z["q"][i] >= .7), p, r["start"] == 0, f)
    return out

def steps_up(p, y):
    """best rising curve (pool neighbours that go down)"""
    o = np.argsort(p); b = [[v, 1.] for v in y[o]]; i = 0
    while i < len(b) - 1:
        if b[i][0] > b[i + 1][0]: a, c = b[i], b.pop(i + 1); b[i] = [(a[0] * a[1] + c[0] * c[1]) / (a[1] + c[1]), a[1] + c[1]]; i = max(0, i - 1)
        else: i += 1
    return p[o], np.concatenate([np.full(int(n), v) for v, n in b])

if __name__ == "__main__":
    T = {a: table(a) for a in sys.argv[1:]}; ks = sorted(set.intersection(*[set(t) for t in T.values()])); so = np.array([k.split("_")[1] for k in ks]); u = np.unique(so); rng = np.random.default_rng(0); pick = rng.integers(0, len(u), (4000, len(u))); base = None; res = {}
    def ci(d, m): S = np.array([(d * m)[so == x].sum() for x in u]); C = np.array([m[so == x].sum() for x in u]); return (100 * np.r_[d[m].mean(), np.percentile(S[pick].sum(1) / np.maximum(1, C[pick].sum(1)), [2.5, 97.5])]).round(1).tolist()
    def both(d, m):
        g = [np.array([(d * q)[so == x].sum() for x in u])[pick].sum(1) / np.maximum(1, np.array([q[so == x].sum() for x in u])[pick].sum(1)) for q in (m, ~m)]; v = (g[0] + g[1]) / 2; return (100 * np.r_[(d[m].mean() + d[~m].mean()) / 2, np.percentile(v, [2.5, 97.5])]).round(1).tolist()
    for a, t in T.items():
        y, p, st, f = (np.array([t[k][j] for k in ks]) for j in range(4)); st = st.astype(bool); o = np.argsort(-p, kind="stable"); c = np.zeros(len(y))
        for g in range(6): px, py = steps_up(p[f != g], y[f != g]); c[f == g] = np.interp(p[f == g], px, py)
        r = dict(hums=len(y), right=round(100 * y.mean(), 1), starts_on_1=round(100 * y[st].mean(), 1), does_not=round(100 * y[~st].mean(), 1), surest_right={f"{int(100 * s)}%": round(100 * y[o[:int(s * len(y))]].mean(), 1) for s in (.1, .2, .3, .5)}, brier=[round(float(np.mean((q - y) ** 2)), 3) for q in (p, c)], says_90_after_correction=[round(100 * float((c >= .9).mean()), 1), round(100 * float(y[c >= .9].mean()) if (c >= .9).any() else 0, 1)])
        if base is None: base = y
        else: r["minus_first"] = dict(all=ci(y - base, y == y), starts_on_1=ci(y - base, st), does_not=ci(y - base, ~st), average_of_both=both(y - base, st))
        res[a] = r; print(a); [print("   ", i, v) for i, v in r.items()]
    W = [(a, RD.R / f"results/reader/whole_{a.split(':')[0]}.json") for a in sys.argv[1:3]]
    if len(W) == 2 and all(p.is_file() for _, p in W) and all(a.endswith(":0") for a, _ in W):
        X, Y = ({r["k"]: r for r in json.loads(p.read_text())["rows"] if r["kind"] == "real"} for _, p in W); d = np.array([Y[k]["all"] - X[k]["all"] if k in X and k in Y else 0. for k in ks]); res["chords second minus first"] = ci(d, np.array([k in X and k in Y for k in ks])); print("chords, second minus first", res["chords second minus first"])
    (RD.R / "results/reader/compare_beats.json").write_text(json.dumps(res, indent=1))
