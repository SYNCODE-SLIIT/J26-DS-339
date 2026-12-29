"""Which notes to steady? Hand rules against a small trained gate, person left out. python tools/sure_learn.py"""
from sure_gate import *
NAMES = "peak next_peak inside_peak sounding wobble border length voiced same_as_neighbour split_by_reader reader_off reader_agrees".split()
def rows(q):
    """per inside note: features, was 1.2 right, is the new sound right (true note nearest to it)"""
    N, l, a, b = whole(q["inside"]), q["lab"], whole(q["ours"]), whole(q["all"]); ha, hb = hit(a, l), hit(b, l); e = H.errors(a, N); X = []
    for i, (s, d, p) in enumerate(N): X.append(q["sure"][i][:8] + [float(q["sure"][i][8] < .5), float(((a[:, 0] > s + .06) & (a[:, 0] < s + d - .05)).sum()), min(abs(e[i]), .3), float(abs(e[i]) <= .05)])
    j = np.array([int(np.argmin(np.abs(N[:, 0] - t))) for t in l[:, 0]]); ya, yb = np.zeros(len(N)), np.zeros(len(N)); np.add.at(ya, j, ha); np.add.at(yb, j, hb); return np.array(X), ya, yb
def data():
    Q = []
    for p in sorted(O13.glob("gate_*.json")):
        q = json.loads(p.read_text())
        if q: q["lab"] = written(q["name"], q["labels"][0])[0]; q["lab"] = q["lab"][q["lab"][:, 0] < 9.8]; Q.append(q)
    return Q
if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import HistGradientBoostingClassifier as HG; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    Q = data(); print(len(Q), "hums"); table(Q, [[q["lab"]] for q in Q], [q["name"][:3] for q in Q], ("before", "ours", "all", "inside"))
    R_ = [rows(q) for q in Q]; X = np.concatenate([r[0] for r in R_]); u = np.concatenate([r[1] for r in R_]); v = np.concatenate([r[2] for r in R_]); w = np.concatenate([[q["name"][:3]] * len(r[0]) for q, r in zip(Q, R_)]); g = v - u; print(len(X), "notes; helped", int((g > 0).sum()), "harmed", int((g < 0).sum())); agree = X[:, 11] == 1; clean = agree & (X[:, 9] == 0)
    say = lambda n, m: print(f"  {n:46s} opens {100 * m.mean():3.0f}% | helped {int((m & (g > 0)).sum())} harmed {int((m & (g < 0)).sum())} | net {int(g[m].sum())}")
    say("every note", np.ones(len(X), bool)); say("only where the reader does not agree with us", ~agree); say("... or splits the note", ~clean)
    for b in (.05, .1, .15, .2): say(f"not clean, pitch at least {b} from the border", ~clean & (X[:, 5] >= b))
    say("... .1, wobble under .4, longer than .12 s", ~clean & (X[:, 5] >= .1) & (X[:, 4] < .4) & (X[:, 6] > .12))
    m = g != 0
    for name, C_ in (("logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.3))), ("trees", lambda: HG(max_depth=3, max_iter=60, learning_rate=.08))):
        P = np.zeros(len(X))
        for p in sorted(set(w)): t = m & (w != p); P[w == p] = C_().fit(X[t], g[t] > 0).predict_proba(X[w == p])[:, 1]
        for c in (.4, .5, .6, .7, .8): say(f"{name}, chance {c}", P >= c); say(f"{name}, chance {c}, not clean", (P >= c) & ~clean)
    M = make_pipeline(StandardScaler(), LogisticRegression(C=.3)).fit(X[m], g[m] > 0); print(dict(zip(NAMES, M[-1].coef_[0].round(2))))
