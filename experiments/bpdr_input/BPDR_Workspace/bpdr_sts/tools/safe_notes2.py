"""SAFE NOTES 2, development: what failed, and a learned risk with and without the key doubt. Rules in PLAN.md. python tools/safe_notes2.py"""
from safe_notes_band import *
from sklearn.linear_model import LogisticRegression
def feats(r, kind):
    W = r["W"]; n = len(W); pad = np.vstack([W[:1] * 0, W, W[:1] * 0]); near = (pad[:-2] + pad[2:]) / 2; share = np.tile(W.mean(0), (n, 1)); X = [np.sqrt(W), np.sqrt(near), np.sqrt(share), share, W > 0]; X = np.stack([np.asarray(x, float) for x in X], 2); q = r["q"]; deg = lambda p: np.array([[p[(pc - d) % 12] for d in range(12)] for pc in range(12)])
    if kind == "DOUBT": K = deg(q)
    elif kind == "TOP KEY": h = deg(np.eye(12)[q.argmax()]); K = np.hstack([h, h * q.max()])
    else: return X.reshape(n * 12, -1)
    return np.concatenate([X, np.tile(K, (n, 1, 1))], 2).reshape(n * 12, -1)
def main():
    P = pieces(); BC = {k: v for p in O.glob("band_chroma_?.pkl") for k, v in pickle.loads(p.read_bytes()).items()}; half = np.arange(len(P)) % 2; grid = np.r_[.5:6.01:.1]; Ts = {h: grid[np.argmin([-np.mean([np.log(soft(r["p"], t)[r["true"]]) for r, x in zip(P, half) if x != h]) for t in grid])] for h in (0, 1)}
    for r, h in zip(P, half): r["q"] = soft(r["p"], Ts[h])
    f = 11025 / 1024
    for r in P: r["Y"] = np.array([np.argsort(np.argsort(BC[r["k"]][:, int(t * f):max(int(t * f) + 1, int((t + STEP) * f))].mean(1))) < 5 for t in r["at"]])
    E, who, true, B = arms(P, Ts, 1., BC); row = np.arange(len(who))[:, None]; assert (B == np.concatenate([r["Y"] for r in P])).all(); C = E["B risk, own chords"][0]; out = SCALE[true[:, None], C] == 0; w = B[row, C]
    print("WHAT FAILED, full chords by risk:", len(w) * 3, "notes, weak in the band", round(100 * w.mean(), 1), "of 100: outside the scale", round(100 * (w & out).mean(), 1), ", inside the scale", round(100 * (w & ~out).mean(), 1)); CT = E["thirds dropped evenly"][0]
    for m, z in (("top key right", [r["q"].argmax() == r["true"] for r in P]), ("top key wrong", [r["q"].argmax() != r["true"] for r in P])): z = np.concatenate([np.full(len(r["W"]), x) for r, x in zip(P, z)]); print("  top key's chords,", m, ": weak in the band", round(100 * B[row, CT][z].mean(), 1))
    art = np.unique(who); fo = dict(zip(np.random.default_rng(3).permutation(art), np.arange(len(art)) % 5)); S_ = {}
    for kind in ("NO KEY", "TOP KEY", "DOUBT"):
        X = [feats(r, kind) for r in P]; F = np.array([fo[r["artist"]] for r in P]); Z = [None] * len(P)
        for k in range(5):
            M = LogisticRegression(C=1., max_iter=1000).fit(np.concatenate([x for x, g in zip(X, F) if g != k]), np.concatenate([r["Y"].ravel() for r, g in zip(P, F) if g != k]))
            for i in np.where(F == k)[0]: Z[i] = M.predict_proba(X[i])[:, 1].reshape(-1, 12)
        bad = np.concatenate(Z); W = np.concatenate([r["W"] for r in P]); s = np.array([W[:, list(c)].sum(1) - bad[:, list(c)].sum(1) for c in TRIADS]).T; ch = np.array(TRIADS)[s.argmax(1)]; S_[kind] = (ch, bad[row, ch]); y = np.concatenate([r["Y"] for r in P]); print(f"{kind:8s} log loss {-np.mean(np.log(np.where(y, bad, 1 - bad))):.4f}  fit to the sung notes {100 * W[row, ch].sum(1).mean():.1f}")
    u = np.unique(who); ix = np.random.default_rng(1).integers(0, len(u), (4000, len(u))); res = {}
    def rate(w, k): a = np.array([(w * k)[who == q].sum() for q in u]); b = np.array([k[who == q].sum() for q in u]); return 100 * a.sum() / b.sum(), 100 * a[ix].sum(1) / np.maximum(b[ix].sum(1), 1e-9)
    for full in (1., .85, .7):
        E = arms(P, Ts, full, BC)[0]; E.pop("A risk, top key's chords"); E.update({n: (c, drop(b, full)[0]) for n, (c, b) in S_.items()}); print(f"\nfullness {full:.0%}")
        for name, bad in (("scale", lambda C: 1 - SCALE[true[:, None], C]), ("band", lambda C: B[row, C].astype(float))):
            V = {n: rate(bad(C), k) for n, (C, k) in E.items()}; L = list(V); best = min(L[:6], key=lambda n: V[n][0]); res[f"{full} {name}"] = {n: float(v[0]) for n, v in V.items()}; print(" ", name, {n: round(float(v[0]), 1) for n, v in V.items()})
            for n in (best, "NO KEY", "TOP KEY"): print(f"    DOUBT against {n}: {V[n][0] - V['DOUBT'][0]:+.1f} fewer", np.percentile(V[n][1] - V["DOUBT"][1], [2.5, 97.5]).round(1))
    (O / "safe_notes2.json").write_text(json.dumps(res, indent=1))
if __name__ == "__main__": torch.set_num_threads(3); main()
