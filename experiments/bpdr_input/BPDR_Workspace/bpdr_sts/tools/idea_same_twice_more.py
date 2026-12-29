"""After idea 4: is the change in chords also there in single causes, and does the simplest fix (voting over 4 copies) already remove it? Two separate groups of 4 copies are compared. python tools/idea_same_twice_more.py"""
from idea_same_twice import *
L = [r for p in sorted(O.glob("twice_*.pkl")) for r in pickle.loads(p.read_bytes())]; who = SPLIT["build"]; by = lambda f, L=L: 100 * np.mean([np.nanmean([f(r) for r in L if r["s"] == s]) for s in who])
def vote(Z): Z = np.where(np.isnan(Z.astype(float)), -99, Z).astype(int) + 99; return np.array([np.bincount(z).argmax() for z in Z.T]) - 99
def typical(Z): Z = np.nan_to_num(Z.astype(float), nan=-99); return Z[int(np.argmax([(a == Z).mean() for a in Z]))]
for n in ("chords", "Y"):
    one = lambda r: np.mean([np.mean(np.nan_to_num(r[n][i].astype(float), nan=-99) != np.nan_to_num(r[n][j].astype(float), nan=-99)) for i in range(1, 9) for j in range(i)])
    print({"chords": "chord", "Y": "note"}[n], "changes, % of time: one copy", round(by(one), 1), "| vote of 4", round(by(lambda r: np.mean(vote(r[n][1:5]) != vote(r[n][5:]))), 1), "| most typical of 4", round(by(lambda r: np.mean(typical(r[n][1:5]) != typical(r[n][5:]))), 1), "| by singer, one copy", [round(100 * np.mean([one(r) for r in L if r["s"] == s]), 1) for s in who])
def why(r):
    a = []
    for i in range(1, 9): k = r["key"][i] == r["key"][0]; b = abs(np.log2(max(r["tempo"][i], 1) / max(r["tempo"][0], 1))) <= .06; a.append((k, b, np.mean(r["chords"][i] != r["chords"][0])))
    return a
W_ = np.array([x for r in L for x in why(r)], float)
for k, b in ((1, 1), (0, 1), (1, 0), (0, 0)): m = (W_[:, 0] == k) & (W_[:, 1] == b); print("same key" if k else "other key", "+", "same speed" if b else "other speed", f"| {100 * m.mean():.0f}% of copies, chords changed {100 * W_[m, 2].mean():.0f}% of time, share of all change {100 * W_[m, 2].sum() / W_[:, 2].sum():.0f}%")
c = np.array([np.mean([x[2] for x in why(r)]) for r in L]); print("recordings with more than 10% of chords changed:", int((c > .1).sum()), "of", len(c), "| more than half:", int((c > .5).sum()))
