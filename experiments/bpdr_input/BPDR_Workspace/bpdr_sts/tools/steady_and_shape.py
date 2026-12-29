"""Pilot: hold the pitch steady inside each note, then shape the loudness. Rule in PLAN.md (WHAT IS LEFT TO IMPROVE). Practice recordings only.
python tools/steady_and_shape.py run PART OF | score"""
from true_notes_limit import *
from reader_ceiling import Voice, flat
D = R / "results/steady_and_shape"; D.mkdir(parents=True, exist_ok=True); AR = lambda v: np.array(v, float).reshape(-1, 3)
def whole(T): T = AR(T).copy(); T[:, 2] = np.round(T[:, 2]); return T
def run2(i, m):
    import torch; torch.set_num_threads(1)
    for kind, d in jobs()[i::m]:
        f = D / f"{kind}_{d.name}.json"
        if f.is_file(): continue
        x, sr = H._load(d / "input.wav"); x = H._to_rate(x, sr); x = x * min(1., .98 / np.abs(x).max()); q = json.loads((C / f"{kind}_{d.name}.json").read_text()); V = Voice(x, H.SR); out = {}
        for name, T in (("our notes", whole(q["inside"])), ("true notes", whole(q["labels"][0]))):
            y = V.make(flat(V.m, V.tp, T, 0.)); y = y * min(1., .98 / np.abs(y).max()); _, k, a, b = H.shape(y, T, H.next_reader); out[f"steady, {name}"], out[f"steady + shape, {name}"] = a.tolist(), b.tolist()
        f.write_text(json.dumps(out)); print(f.stem, flush=True)
def frames(a, l):
    t = np.arange(0, 20, .01); x, y = np.full(len(t), -1.), np.full(len(t), -1.)
    for z, n in ((x, a), (y, l)):
        for s, d, p in n: z[slice(*np.searchsorted(t, [s, s + d]))] = p
    return 100 * (x[y >= 0] == y[y >= 0]).mean()
def score2():
    from better_search import held
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0; G = {}; rng = np.random.default_rng(0); Q = []
    for p in sorted(D.glob("*.json")): Q.append({**json.loads((C / p.name).read_text()), **json.loads(p.read_text())})
    for name, sel in (("hum", lambda q: q["kind"] == "hum"), ("sung", lambda q: q["kind"] == "sung"), ("sung, singers new to the finder", lambda q: q["kind"] == "sung" and held(q["name"]))):
        Z = [q for q in Q if sel(q)]; L = [[whole(l) for l in (q["labels"][1:] if q["kind"] == "sung" else q["labels"])] for q in Z]; F = lambda k, g=f1: np.array([np.mean([g(whole(q[k]), l) for l in ls]) for q, ls in zip(Z, L)]); b = F("ours"); fb = F("ours", frames); print(f"\n{name}, {len(Z)}")
        for k in ("before", "ours", "steady, our notes", "steady + shape, our notes", "true", "steady, true notes", "steady + shape, true notes"):
            v = F(k); e = v - b; ci = np.percentile(e[rng.integers(0, len(e), (4000, len(e)))].mean(1), [2.5, 97.5]).round(1); h = w = 0
            for q, ls in zip(Z, L):
                for l in ls: A, B = hit(whole(q["ours"]), l), hit(whole(q[k]), l); h += (B & ~A).sum(); w += (A & ~B).sum()
            G[name, k] = e; print(f"  {k:28s} F1 {v.mean():5.1f} against 1.2 {e.mean():+5.1f} {ci} helped/harmed {h}/{w} | notes read per true {np.mean([len(q[k]) / len(ls[0]) for q, ls in zip(Z, L)]):.2f} | time on right semitone {F(k, frames).mean():.1f} ({(F(k, frames) - fb).mean():+.1f})")
if __name__ == "__main__": run2(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else score2()
