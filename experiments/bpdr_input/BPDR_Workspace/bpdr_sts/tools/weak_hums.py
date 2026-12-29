"""Choosing notes in weak hums. Rule in PLAN.md (2.5). python tools/weak_hums.py score | train PERSON SEED"""
import collections
from chooser import *
MAJ = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], float); MIN = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1], float); KEYS = np.array([np.roll(m, k) for m in (MAJ, MIN) for k in range(12)]); LAM = (0., .25, .5, 1., 1.5, 2., 3.)
def grid(p, d): return 1 - abs(np.sum(d * np.exp(2j * np.pi * p)) / np.sum(d))           # 0: every note on one even grid, 1: anywhere
def with_scale(P, T, lam):
    """notes picked together with the scale that suits them best; also how well they fit it"""
    b = np.round(T[:, 2]).astype(int)[:, None] + np.arange(CLASSES) - 2; L = np.log(P + 1e-6); S = L[None] + lam * KEYS[:, b % 12]; q = S.max(2).sum(1); k = int(q.argmax()); return S[k].argmax(1) - 2, KEYS[k][b % 12]
def probs(tag):
    G = collections.defaultdict(list)
    for p in sorted(O16.glob(f"gate_{tag}_*.json")):
        for k, v in json.loads(p.read_text()).items(): G[k].append(np.array(v))
    return {k: np.mean(v, 0) for k, v in G.items()}, min((len(v) for v in G.values()), default=0)
def rows(tag="A"):
    P, runs = probs(tag); Q = []
    for k, p in P.items():
        r = short(load(k)); ok = np.isfinite(r["y"])
        if not ok.any(): continue
        T = r["T"]; b = np.round(T[:, 2]); s = np.sort(p, 1); inside = with_scale(p, T, 1.)
        Q.append(dict(k=k, w=k[:3], T=T, P=p, y=r["y"], ok=ok, plain=(b == r["y"])[ok], A=(b + p.argmax(1) - 2 == r["y"])[ok], grid=grid(T[:, 2], T[:, 1]), sure=float(np.mean(p.max(1))), low=float(np.percentile(p.max(1), 25)), scale=float(np.mean([KEYS[:, np.round(T[:, 2]).astype(int) % 12].mean(1).max()])), n=len(T)))
    return Q, runs
def boot(g, rng): return np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1).tolist()
def compare(name, Q, new):
    rng = np.random.default_rng(0); cut = np.sort([q["grid"] for q in Q])[-len(Q) // 3]
    for part, Z in (("all", Q), ("worst third", [q for q in Q if q["grid"] >= cut]), ("the rest", [q for q in Q if q["grid"] < cut])):
        W = sorted({q["w"] for q in Z}); m = lambda f: np.array([100 * np.mean([f(q).mean() for q in Z if q["w"] == w]) for w in W]); a, b, c = m(lambda q: q["plain"]), m(lambda q: q["A"]), m(new); h = sum((new(q) & ~q["A"]).sum() for q in Z); u = sum((q["A"] & ~new(q)).sum() for q in Z)
        print(f"{name:12} {part:12} {len(Z):3} hums | rounding {a.mean():.1f} present {b.mean():.1f} new {c.mean():.1f} | gain {(c - b).mean():+.1f} {boot(c - b, rng)} | helped {h} harmed {u} | by person {dict(zip(W, (c - b).round(1).tolist()))}")
def score():
    Q, runs = rows("A"); print("present chooser:", len(Q), "hums,", runs, "runs"); W = sorted({q["w"] for q in Q}); hit = lambda q, lam: (np.round(q["T"][:, 2]) + with_scale(q["P"], q["T"], lam)[0] == q["y"])[q["ok"]]
    best = {w: LAM[int(np.argmax([np.mean([np.mean([hit(q, l).mean() for q in Q if q["w"] == v]) for v in W if v != w]) for l in LAM]))] for w in W}; print("bonus by person", best); compare("K scale", Q, lambda q: hit(q, best[q["w"]]))
    R, runs = probs("R")
    if runs:
        Z = [q for q in Q if q["k"] in R]; print("arm R:", len(Z), "hums,", runs, "runs"); compare("R trained", Z, lambda q: (np.round(q["T"][:, 2]) + R[q["k"]].argmax(1) - 2 == q["y"])[q["ok"]])
    acc = np.array([100 * q["A"].mean() for q in Q]); rng = np.random.default_rng(1); print("\nasking again, 12 of", len(Q), "hums: right semitones of the asked (all:", acc.mean().round(1), ")")
    for n, s in (("certainty", [q["sure"] for q in Q]), ("lowest quarter", [q["low"] for q in Q]), ("scale fit", [q["scale"] for q in Q]), ("grid distance", [-q["grid"] for q in Q]), ("certainty + scale", [q["sure"] + q["scale"] for q in Q])): i = np.argsort(s); print(f"  {n:18} asked {acc[i[:12]].mean():.1f}  kept {acc[i[12:]].mean():.1f}  rank link {np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(acc)))[0, 1]:.2f}")
    r = [acc[rng.permutation(len(acc))[:12]].mean() for _ in range(4000)]; print("  at random, 95% of draws", np.percentile(r, [2.5, 97.5]).round(1)); print("hums under 70% right:", int((acc < 70).sum()))
_batch = batch
def wider(L, rng, size=24, n=40, real=True):
    """each hum's own mistakes 1 to 2.5 times larger; the numbers that come from the pitch are made again"""
    M = []
    for _ in range(size):
        r = L[rng.integers(len(L))]; ok = np.isfinite(r["y"]); c = 1 + 1.5 * rng.random(); e = np.where(ok, r["T"][:, 2] - np.nan_to_num(r["y"]), 0.); mid = np.median(e[ok]); T = r["T"].copy(); T[:, 2] = np.where(ok, np.nan_to_num(r["y"]) + mid + c * (e - mid), T[:, 2]); p = T[:, 2]; x = r["x"].copy(); x[:, 0], x[:, 1], x[:, 2] = np.sin(2 * np.pi * p), np.cos(2 * np.pi * p), 2 * (p - np.round(p)); M.append(dict(r, T=T, x=x))
    return _batch(M, rng, size, n, real)
if __name__ == "__main__":
    if sys.argv[1] == "score": score()
    else:
        import chooser as C
        C.batch = wider; w, seed = sys.argv[2], int(sys.argv[3]); C.train("A", w, seed, "gate") if False else None
        f = O16 / f"gate_R_{w}_{seed}.json"
        if not f.is_file():
            torch.set_num_threads(2); Q = [k for k in tested("gate") if k[:3] == w and (O16 / f"notes/{k}.npz").is_file()]; songs = {k.split("_")[1] for k in Q}; shut = set(tested("test2")); L = [load(p.stem) for p in sorted((O16 / "notes").glob("*.npz")) if p.stem[:3] != w and p.stem.split("_")[1] not in songs and p.stem not in shut]; print(w, seed, "learns from", len(L), "on", C.DEV, flush=True); M = C.learn(L, "A", seed); f.write_text(json.dumps({k: ask(M, short(load(k))).round(4).tolist() for k in Q}))
