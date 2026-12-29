"""Go or no-go before training: does evidence learned from read/sung pairs help to know which notes are right? Training songs only. python tools/evidence_gate.py"""
import json, itertools
import numpy as np
import evidence_notes as N
from bpdr_sts import evidence_data as D

def local(c, v, e, at, half=25):
    """ten numbers about the second around frame `at`"""
    a, b = max(0, at - half), min(len(c), at + half); c, v, e = c[a:b], v[a:b], e[a:b]; w = 5
    if v.sum() < 8: return None
    d = np.abs(c[w:] - c[:-w]); d = d[np.isfinite(d)]
    if len(d) < 4: return None
    k = np.flatnonzero(np.diff(np.r_[0, v, 0])); run = (k[1::2] - k[::2]) * .02; x = c[np.isfinite(c)]; f = np.r_[0, (np.abs(np.nan_to_num(c[w:] - c[:-w], nan=999)) < 40), 0].astype(int); s = np.flatnonzero(np.diff(f)); flat = (s[1::2] - s[::2]).max() * .02 if len(s) else 0
    return np.array([np.mean(d < 30), np.mean(d < 60), np.log(np.median(d) + 1), np.log(np.percentile(d, 90) + 1), np.log(np.ptp(x) + 10), v.mean(), np.log(run.mean() + .02), np.median(np.abs(e[w:] - e[:-w])), e.std(), flat])

def pairs(seed=0):
    """groups x excerpts x 3 pitch steps x 3 length steps x numbers. The same sounds in every cell."""
    rng = np.random.default_rng(seed); out, grp = [], []; S = (0, .5, 1)
    for g, who in enumerate(D.GROUPS):
        for w in who:
            for p in sorted((D.NUS / w / "read").glob("*.wav")):
                P = D.lined_up(w, p.stem); A, B = D.curves(p), D.curves(D.NUS / w / "sing" / p.name)
                for i in rng.integers(0, len(P) - 24, 14):
                    cell = []
                    for a, b in itertools.product(S, S):
                        q = P[i:i + 24]; m = D.morph(A, B, q, a, b); cell.append(local(m["c"], m["v"], m["e"], len(m["c"]) // 2))
                    if all(x is not None for x in cell): out.append(np.array(cell).reshape(3, 3, -1)); grp.append(g)
    return np.array(out), np.array(grp)

def rank(F, same_w):
    """a direction that rises along axis 1 and stays still along axis 2"""
    K = F.shape[-1]; up = np.concatenate([(F[:, 1:] - F[:, :-1]).reshape(-1, K), (F[:, 2:] - F[:, :-2]).reshape(-1, K)]); still = (F[:, :, 1:] - F[:, :, :-1]).reshape(-1, K); w = np.zeros(K)
    for _ in range(1500): q = 1 / (1 + np.exp(np.clip(up @ w, -40, 40))); w += .3 * (up.T @ q / len(up) - same_w * still.T @ (still @ w) / len(still) - .003 * w)
    return w

def fit(X, y, l2=.005):
    m, s = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - m) / s, np.ones(len(X))]; w = np.zeros(Z.shape[1])
    for _ in range(12):
        q = 1 / (1 + np.exp(-Z @ w)); r = np.r_[np.full(len(w) - 1, l2), 0]; w -= np.linalg.solve((Z * (q * (1 - q))[:, None]).T @ Z / len(y) + np.diag(r + 1e-9), Z.T @ (q - y) / len(y) + r * w)
    return lambda A: 1 / (1 + np.exp(-np.c_[(A - m) / s, np.ones(len(A))] @ w))

if __name__ == "__main__":
    L = N.load("train", ("as_recorded", "random1", "random2")); F, g = pairs(); mu, sd = F.reshape(-1, F.shape[-1]).mean(0), F.reshape(-1, F.shape[-1]).std(0); F = (F - mu) / sd; T = F.transpose(0, 2, 1, 3); print("clips", len(L), "pair excerpts", len(F), flush=True); order = {}
    for h in range(4):                                                 # does the order hold for people and songs left out?
        tr, te = g != h, g == h; wp, wt = rank(F[tr], 1.), rank(T[tr], 1.); a, b = F[te] @ wp, F[te] @ wt; order[h] = [round(float(x), 2) for x in (np.mean(a[:, 2] > a[:, 0]), np.mean(b[:, :, 2] > b[:, :, 0]), np.abs(a[:, :, 2] - a[:, :, 0]).mean() / np.abs(a[:, 2] - a[:, 0]).mean(), np.abs(b[:, 2] - b[:, 0]).mean() / np.abs(b[:, :, 2] - b[:, :, 0]).mean())]
    print("left-out groups: [pitch order right, length order right, unwanted/wanted change for pitch, for length]", order); wp, wt = rank(F, 1.), rank(T, 1.)
    un = fit(np.concatenate([F[:, 0, 0], F[:, 2, 2]]), np.r_[np.zeros(len(F)), np.ones(len(F))]); lg = lambda p: np.log(np.clip(p, 1e-6, 1) / np.clip(1 - p, 1e-6, 1)); X, V, y, song, sc = [], [], [], [], []
    for r in L:
        for i in np.flatnonzero(r["known"]):
            q = local(r["c"], r["v"], r["e"], int((r["on"][i] + r["off"][i]) / .04)); V.append(np.zeros(len(mu)) if q is None else (q - mu) / sd); X.append(r["X"][i]); y.append(r["right"][i]); song.append(r["song"]); sc.append(r["scen"])
    X, V, y, song, sc = np.array(X), np.array(V), np.array(y, float), np.array(song), np.array(sc); M = {"simple": X, "simple + paired evidence": np.c_[X, V @ wp, V @ wt], "simple + speech or singing (no pairs)": np.c_[X, lg(un(V))], "simple + the ten numbers": np.c_[X, V]}; u = np.random.default_rng(1).permutation(sorted(set(song))); fold = {s: i % 5 for i, s in enumerate(u)}; fo = np.array([fold[s] for s in song]); P = {n: np.zeros(len(y)) for n in M}
    for n, A in M.items():
        for h in range(5): P[n][fo == h] = fit(A[fo != h], y[fo != h])(A[fo == h])
    res = dict(notes=len(y), order=order); rng = np.random.default_rng(2)
    for s in ("all", "as_recorded", "random"):
        k = np.ones(len(y), bool) if s == "all" else sc == s; B = {n: (p - y) ** 2 for n, p in P.items()}; sm = [(np.array([B[n][k & (song == a)].sum() for n in M]), (k & (song == a)).sum()) for a in u]; S = np.array([a for a, _ in sm]); C = np.array([b for _, b in sm]); i = rng.integers(0, len(u), (4000, len(u))); G = S[i].sum(1) / C[i].sum(1)[:, None]
        res[s] = dict(right=round(float(y[k].mean()), 3), **{n: dict(brier=round(float(B[n][k].mean()), 4), better_than_simple=np.percentile(G[:, 0] - G[:, j], [2.5, 50, 97.5]).round(4).tolist()) for j, n in enumerate(M)}, paired_better_than_unpaired=np.percentile(G[:, 2] - G[:, 1], [2.5, 50, 97.5]).round(4).tolist()); print(s, json.dumps(res[s], indent=1))
    (N.OUT / "gate.json").write_text(json.dumps(res, indent=1))
