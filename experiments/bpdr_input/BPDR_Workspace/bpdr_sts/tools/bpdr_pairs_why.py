"""Did the real-pair training do what it should? On pairs of the held-out person against others (new songs): how often do both hums give the same tune, and how often is that tune right? python tools/bpdr_pairs_why.py FOLD"""
from bpdr_pairs import *
torch.set_num_threads(3); f = int(sys.argv[1]); L, Q = parts(f); full = {r["k"]: r for r in TK.prepare()}; add = lambda r: dict(r, c=[69 + n["cents"] / 100 for n in full[r["k"]]["notes"]]); L = [add(r) for r in L]; tunes = sorted({r["k"].split("_")[1] for r in L}); rng_of("tunes", f).shuffle(tunes); known = set(tunes[:max(4, round(SHARE * len(tunes)))]); A = [r for r in L if r["k"].split("_")[1] in known]; U = [r for r in L if r["k"].split("_")[1] not in known]
def make(R): g = collections.defaultdict(list); [g[tuple(r["k"].split("_")[1:3])].append(i) for i, r in enumerate(R)]; return [(i, j, *m) for v in g.values() for i in v for j in v if i < j for m in [match(R[i], R[j])] if m]
new = lambda k: dict(k=k, z=load(k), on=[n["on"] for n in full[k]["notes"]], off=[n["off"] for n in full[k]["notes"]], move=full[k]["move"]); own = {q["k"] for q in Q}; ph = {tuple(k.split("_")[1:3]) for k in own}; H = [add(new(k)) for k in full if tuple(k.split("_")[1:3]) in ph]; pairs = make(U); HP = [p for p in make(H) if H[p[0]]["k"] in own or H[p[1]]["k"] in own][:150]
def notes(M, r):
    s = sample(r, "real", "normal", rng_of(r["k"])); X, P, _, D = stack([s])
    with torch.no_grad(): m = M(X, P, D)[0].argmax(1).numpy() - W + s[4]
    j = notes_of(r, s[3]); T = r["z"]["T"]; w = np.abs(np.array(r["on"])[:, None] - T[:, 0]).argmin(1); v = np.array([collections.Counter(m[(j == n) & (s[0][:, 1] > 0)].tolist()).most_common(1)[0][0] if ((j == n) & (s[0][:, 1] > 0)).any() else np.nan for n in range(len(r["on"]))]); return v, T[w, 2]
mode = lambda d: collections.Counter(d[np.isfinite(d)].tolist()).most_common(1)[0][0]
for arm in ("labels", "real_pairs"):
    M = fit(arm, A, U, pairs, 70 + f); same, right2, wrong_same = [], [], []
    for i, j, m, _ in HP:
        (a, ta), (b, tb) = notes(M, H[i]), notes(M, H[j]); d = b[m[:, 1]] - a[m[:, 0]]; s = d == mode(d); ra = (a - ta == mode(a - ta))[m[:, 0]]; rb = (b - tb == mode(b - tb))[m[:, 1]]; same.append(s.mean()); right2.append((ra & rb).mean()); wrong_same.append((s & ~ra & ~rb).mean())
    print(RD.WHO[f], arm, len(HP), "pairs | same note in both", round(100 * np.mean(same), 1), "| both right", round(100 * np.mean(right2), 1), "| same but both wrong", round(100 * np.mean(wrong_same), 1), flush=True)
