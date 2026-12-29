"""BPDR with real pairs: two real hums of one tune instead of a computer-made mistake. python tools/bpdr_pairs.py FOLD | all"""
import bpdr_gate2 as G, torch
from bpdr_gate2 import *
from pilot_takes_parts import line_up
ARMS = ("labels", "guesses", "made_e", "real_pairs", "all_labels"); SHARE, STEPS, WARM = .05, 700, 200

def match(a, b):
    """lines up two hums by their found notes only; gives note pairs and how many semitones b sits above a"""
    A, B = np.array(a["c"]), np.array(b["c"]); io = lambda r: np.maximum(.05, np.r_[np.diff(r["on"]), r["off"][-1] - r["on"][-1]]); best = min((line_up(A - np.median(A), B - np.median(B) + s, io(a), io(b))[::-1] for s in np.arange(-3, 3.1, .5)), key=lambda q: q[0]); m = np.array(best[1])
    return (m, float(np.median(B[m[:, 1]] - A[m[:, 0]]))) if len(m) >= 6 else None

def notes_of(r, t):
    j = np.searchsorted(np.array(r["on"]), t + STEP / 2, "right") - 1; return np.where((j >= 0) & (t < np.array(r["off"])[np.clip(j, 0, None)]), j, -1)

def pooled(lp, s, r, k, N):
    """mean chance of each note (on the grid of real semitones, 128 wide) over the time of N found notes"""
    P = lp.softmax(1); j = torch.from_numpy(notes_of(r, s[3])[:len(P)]); ok = (j >= 0) & torch.from_numpy(s[0][:, 1] > 0); H = torch.zeros(N, 128).index_add(0, j[ok], nn.functional.pad(P[ok], (int(s[4]) - W, 128 - int(s[4]) - W - 1))); return H / H.sum(1, keepdim=True).clamp_min(1e-6)

def fit(arm, L, U, pairs, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); M = Net(); opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, STEPS, pct_start=.15); kl = lambda p, q: (p * ((p + 1e-6).log() - (q + 1e-6).log())).sum(-1)
    for step in range(STEPS):
        X, P, Y, D = stack([sample(L[rng.integers(len(L))], "real", "normal", rng, rng.uniform(-6, 6)) for _ in range(8)]); loss = nn.functional.cross_entropy(M(X, P, D).flatten(0, 1), Y.flatten(), ignore_index=-1)
        if step >= WARM and arm in ("guesses", "made_e"):
            I = rng.integers(0, len(U), 6); sh = rng.uniform(-6, 6, 6); a = [sample(U[i], "real", "normal", rng, h) for i, h in zip(I, sh)]; e = [spread(np.c_[U[i]["on"], U[i]["off"], U[i]["on"]], q[3], mistakes(np.c_[U[i]["on"], U[i]["off"], U[i]["on"]], float(rng.uniform(0, 1.1)), rng)) / 100 if arm == "made_e" else np.zeros(len(q[3])) for i, q in zip(I, a)]; b = []
            for i, h, q, d in zip(I, sh, a, e):                     # the same sound, other note edges, and (made_e) whole notes moved by a known e
                z = U[i]["z"]; x, p, t, mid = grid(z, h + np.interp(z["t"], q[3], d), edges(U[i]["on"], U[i]["off"], KINDS[rng.integers(4)] if arm == "made_e" else "normal", rng)); b.append((x, p + mid - q[4], q[2], t, q[4])); b[-1][0][:, 0] = b[-1][1] / 6
            Xa, Pa, _, Da = stack(a); Xb, Pb, _, Db = stack(b); la, lb = M(Xa, Pa, Da), M(Xb, Pb, Db); v = (Xa[..., 1] > 0) & ~Da
            if arm == "guesses": q = la.softmax(2).detach(); s, y = q.max(2); k = v & (s > .8); loss = loss + (nn.functional.cross_entropy(lb[k], y[k]) if k.any() else 0.)
            else: qa, qb = la.softmax(2), lb.softmax(2); loss = loss + .5 * (kl(qa.detach(), qb) + kl(qb.detach(), qa))[v].mean()
        if step >= WARM and arm == "real_pairs":
            S, T = [], []
            for n in rng.integers(0, len(pairs), 3): i, j, m, gap = pairs[n]; h = rng.uniform(-6, 6); S += [sample(U[i], "real", KINDS[0], rng, h), sample(U[j], "real", KINDS[0], rng, h - gap)]; T.append((U[i], U[j], m))
            Xa, Pa, _, Da = stack(S); la = M(Xa, Pa, Da); tot = 0.
            for n, (u, w, m) in enumerate(T): A, B = (pooled(la[2 * n + o][:len(S[2 * n + o][0])], S[2 * n + o], r, None, len(r["on"])) for o, r in enumerate((u, w))); A, B = A[m[:, 0]], B[m[:, 1]]; ok = (A.sum(1) > .5) & (B.sum(1) > .5); tot = tot + .5 * (kl(A.detach(), B) + kl(B.detach(), A))[ok].mean() if ok.any() else tot
            loss = loss + tot / 3
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
    return M.eval()

if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] != "all":
        f = int(sys.argv[1]); L, Q = parts(f); C = {r["k"]: [69 + n["cents"] / 100 for n in r["notes"]] for r in TK.prepare()}; L = [dict(r, c=C[r["k"]]) for r in L]; tunes = sorted({r["k"].split("_")[1] for r in L}); rng_of("tunes", f).shuffle(tunes); known = set(tunes[:max(4, round(SHARE * len(tunes)))]); A = [r for r in L if r["k"].split("_")[1] in known]; U = [r for r in L if r["k"].split("_")[1] not in known]; g = collections.defaultdict(list); [g[tuple(r["k"].split("_")[1:3])].append(i) for i, r in enumerate(U)]; pairs = [(i, j, *m) for v in g.values() for i in v for j in v if i < j for m in [match(U[i], U[j])] if m]; print(RD.WHO[f], "with tune", len(A), "without", len(U), "pairs", len(pairs), flush=True); O = []
        for arm, run in [(a, s) for s in range(3) for a in ARMS]:
            part = OUT / f"pairs_{f}_{run}_{arm}.json"
            if part.is_file(): continue
            O = []; M = fit(arm, L if arm == "all_labels" else A, U, pairs, 70 + f + 100 * run)
            with torch.no_grad():
                for r in Q: s = sample(r, "real", "normal", rng_of(r["k"])); X, P, _, D = stack([s]); m = M(X, P, D)[0].argmax(1).numpy(); ok = (s[2] >= 0) & (s[0][:, 1] > 0); sh = lambda z: collections.Counter((z[ok] - s[2][ok]).tolist()).most_common(1)[0][0]; base = np.round(s[1]) + W; O.append(dict(k=r["k"], arm=arm, run=run, right=float((m - s[2] == sh(m))[ok].mean()), plain=float((base - s[2] == sh(base))[ok].mean())))
            part.write_text(json.dumps(O)); print(RD.WHO[f], run, arm, round(100 * np.mean([o["right"] for o in O if o["arm"] == arm]), 1), flush=True)
    else:
        O = [o for p in sorted(OUT.glob("pairs_?_?_*.json")) for o in json.loads(p.read_text())]; B = collections.defaultdict(list); [B[o["arm"], o["k"]].append(o["right"]) for o in O]; D = {a: {k: float(np.mean(v)) for (x, k), v in B.items() if x == a} for a in ARMS}; ks = sorted(D["labels"]); so = np.array([k.split("_")[1] for k in ks]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); V = {a: np.array([D[a][k] for k in ks]) for a in ARMS}; ci = lambda d: (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])]).round(1).tolist(); res = dict(hums=len(ks), songs=len(u), right={a: round(100 * float(v.mean()), 1) for a, v in V.items()}, rounding=round(100 * float(np.mean([o["plain"] for o in O])), 1))
        for a in ("labels", "guesses", "made_e", "all_labels"): d = V["real_pairs"] - V[a]; res[f"real_pairs minus {a}"] = dict(ci=ci(d), people={w: round(100 * float(d[[k[:3] == w for k in ks]].mean()), 1) for w in sorted({k[:3] for k in ks})})
        (OUT / "pairs.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
