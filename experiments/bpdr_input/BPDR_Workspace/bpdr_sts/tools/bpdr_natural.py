"""Do real mistakes teach better than computer-made ones? python tools/bpdr_natural.py FOLD | all"""
import bpdr_frames as BF, bpdr_gate2 as G, torch
from bpdr_gate2 import *
from bpdr_real_mistakes_lib import errors
plain = BF.mistakes

def copied(LIB, T, rng):
    """a stretch of another person's real mistakes, in their real order, sometimes made bigger"""
    n = len(T); d = LIB[rng.integers(len(LIB))]; d = np.resize(d, max(n, len(d))); i = rng.integers(len(d) - n + 1); return d[i:i + n] * rng.uniform(.5, 2.)

if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] != "all":
        f = int(sys.argv[1]); L, Q = parts(f); full = {r["k"]: r for r in TK.prepare()}; LIB = [d for r in L for d in [errors(full[r["k"]])] if np.isfinite(d).mean() > .8 and np.nanstd(d) > 25]; LIB = [np.where(np.isfinite(d), d, 0.) for d in LIB]; O = []
        for arm in "ABC":
            G.mistakes = (lambda T, how, rng: copied(LIB, T, rng) if isinstance(how, float) else plain(T, how, rng)) if arm == "C" else (lambda T, how, rng: plain(T, "real" if arm == "B" else how, rng)) if arm == "B" else plain
            M = train(L, 50 + f); G.mistakes = plain
            with torch.no_grad():
                for r in Q:
                    for how in ("real", "bad"):
                        s = sample(r, how, "normal", rng_of(r["k"], how, "normal")); X, P, _, D = stack([s]); m = M(X, P, D)[0].argmax(1).numpy() - W + s[4]; vo = s[0][:, 1] > 0; T = r["z"]["T"]; y = s[2] - W + s[4]; ok = (s[2] >= 0) & vo; sh = lambda z: collections.Counter((z[ok] - y[ok]).tolist()).most_common(1)[0][0]; base = np.round(s[1]) + s[4]; g0 = base - y - sh(base) == 0; g1 = m - y - sh(m) == 0; O.append(dict(k=r["k"], how=how, arm=arm, right=float(g1[ok].mean()), plain=float(g0[ok].mean()), fixed=int((ok & ~g0 & g1).sum()), wrong=int((ok & ~g0).sum()), broken=int((ok & g0 & ~g1).sum()), good=int((ok & g0).sum())))
            q = [o for o in O if o["arm"] == arm and o["how"] == "real"]; print(RD.WHO[f], arm, len(LIB), round(100 * np.mean([o["right"] for o in q]), 1), "rounding", round(100 * np.mean([o["plain"] for o in q]), 1), flush=True)
        (OUT / f"natural_{f}.json").write_text(json.dumps(O))
    else:
        O = [o for p in sorted(OUT.glob("natural_?.json")) for o in json.loads(p.read_text())]; res = {}
        for how in ("real", "bad"):
            D = {a: {o["k"]: o for o in O if o["arm"] == a and o["how"] == how} for a in "ABC"}; ks = sorted(D["A"]); so = np.array([k.split("_")[1] for k in ks]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); V = {a: np.array([D[a][k]["right"] for k in ks]) for a in D}; V["round"] = np.array([D["A"][k]["plain"] for k in ks]); ci = lambda d: (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])]).round(1).tolist(); tot = lambda a, n: sum(D[a][k][n] for k in ks)
            res[how] = dict(hums=len(ks), right={a: round(100 * float(v.mean()), 1) for a, v in V.items()}, fixed={a: round(100 * tot(a, "fixed") / max(1, tot(a, "wrong")), 1) for a in D}, broken={a: round(100 * tot(a, "broken") / tot(a, "good"), 2) for a in D}, C_minus_A=ci(V["C"] - V["A"]), B_minus_A=ci(V["B"] - V["A"]), C_minus_rounding=ci(V["C"] - V["round"]), by_person={w: round(100 * float((V["C"] - V["A"])[[k[:3] == w for k in ks]].mean()), 1) for w in sorted({k[:3] for k in ks})}); print(how, json.dumps(res[how]))
        (OUT / "natural.json").write_text(json.dumps(res, indent=1))
