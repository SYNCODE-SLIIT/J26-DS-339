"""SAFE NOTES version B, frozen, on other people. Rules in PLAN.md. python tools/safe_notes_mir.py"""
from safe_notes_band import *
T0 = 1.7
def piece(R, n, true, who, k):
    n = n[:200]; m = np.array([q["cents"] for q in n]) / 100 + 69; pc = np.round(m + tuning(m)).astype(int) % 12; c = chances(R, n); W = []; at = []
    for a in np.arange(n[0]["on"], n[-1]["off"], STEP):
        h = np.bincount(pc, [max(0., min(q["off"], a + STEP) - max(q["on"], a)) for q in n], 12)
        if h.sum() >= .3: W.append(h / h.sum()); at.append(0.)
    return dict(k=k, artist=who, true=true, q=soft(np.array([c[RM == q].sum() for q in range(12)]), T0), W=np.array(W), at=np.array(at)) if W else None
def show(name, P):
    BC = {r["k"]: np.zeros((12, 50)) for r in P}; print(f"\n{name}: {len(P)} pieces, {len({r['artist'] for r in P})} groups, top key right {100 * np.mean([r['q'].argmax() == r['true'] for r in P]):.1f}%"); res = {}
    for full in (1., .85, .7):
        E, who, true, _ = arms(P, {}, full, BC); u = np.unique(who); ix = np.random.default_rng(1).integers(0, len(u), (4000, len(u))); V = {}; by = {}
        for n, (C, k) in E.items(): w = 1 - SCALE[true[:, None], C]; a = np.array([(w * k)[who == q].sum() for q in u]); b = np.array([k[who == q].sum() for q in u]); V[n] = (100 * a.sum() / b.sum(), 100 * a[ix].sum(1) / np.maximum(b[ix].sum(1), 1e-9)); by[n] = a / np.maximum(b, 1e-9)
        L = list(V); best = min(L[:6], key=lambda n: V[n][0]); B_ = L[7]; res[full] = {n: float(v[0]) for n, v in V.items()}; print(f" {full:.0%}", {n: round(float(v[0]), 1) for n, v in V.items()}); print(f"     B against {best}: {V[best][0] - V[B_][0]:+.1f} fewer", np.percentile(V[best][1] - V[B_][1], [2.5, 97.5]).round(1), f"| groups better {int((by[B_] < by[best]).sum())} of {len(u)}")
    return res
if __name__ == "__main__":
    torch.set_num_threads(3); R = A.load(); M = [r for p in sorted(O.glob("mir_?.pkl")) for r in pickle.loads(p.read_bytes())]; P = [piece(R, r["N"], r["true"], str(r["who"]), i) for i, r in enumerate(M) if len(r["N"]) >= 5]; res = {"mir": show("MIR-1K singing", [p for p in P if p])}
    Ms, cut = finders(); lab = {r["k"]: r for r in TK.prepare()}; Q = []
    for k in RD.ready("dev"):
        if k in lab:
            N = read(Ms, cut, TR.load(k))[0]; y = TK.label(lab[k])
            if len(N) >= 5: Q.append(piece(R, N, int(RM[int(np.argmax(y))]), k.split("_")[1], k))
    res["hums"] = show("real hums (information only)", [p for p in Q if p]); (O / "safe_notes_mir.json").write_text(json.dumps(res, indent=1))
