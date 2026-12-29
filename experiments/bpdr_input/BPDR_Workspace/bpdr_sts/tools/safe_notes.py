"""SAFE NOTES feasibility: play fewer, safer notes when the key is in doubt. Rules in PLAN.md. python tools/safe_notes.py"""
from song_key import *
SCALE = np.array([[(n - c) % 12 in MAJOR for n in range(12)] for c in range(12)], float)          # class x note
TRIADS = [(r, (r + t) % 12, (r + 7) % 12) for r in range(12) for t in (4, 3)]; STEP = 2.
def pieces():
    N = {k: v for p in O.glob("notes_?.pkl") for k, v in pickle.loads(p.read_bytes()).items()}; J = {r["id"]: r for p in O.glob("labels_?.json") for r in json.loads(p.read_text())}; R = A.load(); out = []
    for v in voices()[0]:
        n = N[v["k"]][0][:200]; m = np.array([q["cents"] for q in n]) / 100 + 69; pc = np.round(m + tuning(m)).astype(int) % 12; c = chances(R, n); W = []; at = []
        for a in np.arange(n[0]["on"], n[-1]["off"], STEP):
            h = np.bincount(pc, [max(0., min(q["off"], a + STEP) - max(q["on"], a)) for q in n], 12)
            if h.sum() >= .3: W.append(h / h.sum()); at.append(a)
        out.append(dict(k=v["k"], artist=J[v["k"]]["artist"], true=v["A"], p=np.array([c[RM == q].sum() for q in range(12)]), W=np.array(W), at=np.array(at)))
    return out
def soft(p, T): q = (p + 1e-6) ** (1 / T); return q / q.sum()
def chords(W, q):
    risk = 1 - q @ SCALE; s = np.array([[w[list(c)].sum() - risk[list(c)].sum() for c in TRIADS] for w in W]) + .01 * np.array([W.mean(0)[list(c)].sum() for c in TRIADS]); return np.array(TRIADS)[s.argmax(1)], risk
def drop(order, full):
    """remove whole notes, highest order first, until the share `full` is left; the last one partly"""
    x = order.ravel(); n = (1 - full) * x.size; keep = np.ones(x.size); i = np.argsort(-x, kind="stable"); can = i[np.isfinite(x[i]) & (x[i] > -1e8)]; k = int(n); keep[can[:k]] = 0
    if k < len(can): keep[can[k]] = 1 - (n - k)
    return keep.reshape(order.shape), len(can) >= n
def main():
    P = pieces(); hot = lambda p: np.eye(12)[p.argmax()]; half = np.arange(len(P)) % 2; grid = np.r_[.5:6.01:.1]; Ts = {h: grid[np.argmin([-np.mean([np.log(soft(r["p"], t)[r["true"]]) for r, x in zip(P, half) if x != h]) for t in grid])] for h in (0, 1)}
    for r, h in zip(P, half): r["q"] = soft(r["p"], Ts[h])
    top = np.array([r["q"].max() for r in P]); ok = np.array([r["q"].argmax() == r["true"] for r in P]); print(len(P), "pieces, top key right", round(100 * ok.mean(), 1), "| temperature", Ts, "| said / right by thirds of sureness", [(round(100 * top[i].mean()), round(100 * ok[i].mean())) for i in np.array_split(np.argsort(top), 3)])
    X = {n: [] for n in ("C", "w", "risk", "sure", "who", "deg", "fit")}; Y = {n: [] for n in ("C", "w", "risk", "fit")}
    for i, r in enumerate(P):
        for Z, q in ((X, hot(r["q"])), (Y, r["q"])):
            C, _ = chords(r["W"], q); Z["C"].append(C); Z["w"].append(1 - SCALE[r["true"]][C]); Z["risk"].append((1 - r["q"] @ SCALE)[C]); Z["fit"].append(np.take_along_axis(r["W"], C, 1).sum(1))
        X["sure"].append(np.full(len(r["W"]), top[i])); X["who"].append(np.full(len(r["W"]), r["artist"])); X["deg"].append(np.isin((X["C"][-1] - r["q"].argmax()) % 12, (5, 11)))
    X = {k: np.concatenate(v) for k, v in X.items()}; Y = {k: np.concatenate(v) for k, v in Y.items()}; s = X["sure"][:, None]; third = np.array([[-1e9, 1, -1e9]]); jit = np.random.default_rng(0).random(X["w"].shape) * 1e-6; who = X["who"]; u = np.unique(who); ix = np.random.default_rng(1).integers(0, len(u), (4000, len(u)))
    def rate(w, k): a = np.array([(w * k)[who == q].sum() for q in u]); b = np.array([k[who == q].sum() for q in u]); return 100 * a.sum() / b.sum(), 100 * a[ix].sum(1) / b[ix].sum(1)
    res = {}
    for full in (1., .85, .7):
        E = {"thirds dropped evenly": (X["w"], np.where(third > 0, 1 - 3 * (1 - full), 1.) * np.ones_like(X["w"]), True), "THRESHOLD": (X["w"], *drop(np.where(third > 0, 1 - s + jit, -1e9), full)), "FOURTH AND SEVENTH": (X["w"], *drop(np.where(X["deg"], 5 - s, np.where(third > 0, 1 - s, -1e9)) + jit, full)), "A risk, top key's chords": (X["w"], *drop(X["risk"] + jit, full)), "B risk, own chords": (Y["w"], *drop(Y["risk"] + jit, full))}; V = {n: rate(w, k) for n, (w, k, _) in E.items()}; print(f"\nfullness {full:.0%}")
        for n, (w, k, e) in E.items(): print(f"  {n:26s} wrong notes {V[n][0]:5.1f}%  notes kept {k.mean():.3f}{'' if e else '  (cannot drop enough)'}")
        best = min(list(E)[:3], key=lambda n: V[n][0]); res[full] = {n: v[0] for n, v in V.items()}
        for n in list(E)[3:]: d = V[best][1] - V[n][1]; print(f"  {n[:1]} against {best}: {V[best][0] - V[n][0]:+.1f} fewer", np.percentile(d, [2.5, 97.5]).round(1))
    print("\nchords fit the sung notes: top key", round(100 * X["fit"].mean(), 1), "| B", round(100 * Y["fit"].mean(), 1), "|", len(u), "artists,", len(who), "chords"); (O / "safe_notes.json").write_text(json.dumps(res, indent=1, default=float))
if __name__ == "__main__": torch.set_num_threads(4); main()
