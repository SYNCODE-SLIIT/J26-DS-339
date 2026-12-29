"""2.0 candidate: steady the pitch inside notes so that the fixed reader hears each note once and at the right time. Rule in PLAN.md.
python tools/sure_notes.py run PART OF HALF | score HALF     (practice recordings; HALF 0 = design, 1 = check)"""
from steady_check import *
O11 = R / "results/sure_notes"; O11.mkdir(exist_ok=True); GAP, DIP_S, LATEST = .05, .07, .13
def line(V, N, S, wait, dip):
    """pitch line: note i of S held from start + wait[i] to its end; the last DIP_S before a repeated note goes `dip` semitones down. Everything else stays as sung"""
    y = V.m.copy(); t = V.tp; ok = np.isfinite(y)
    for i in np.flatnonzero(S):
        s, d, p = N[i]; e = s + d; y[(t >= s + min(wait[i], .5 * d)) & (t < e) & ok] = p
        if dip and i + 1 < len(N) and N[i + 1, 2] == p and N[i + 1, 0] - e < GAP: s2 = N[i + 1, 0]; y[(t >= max(s + .4 * d, s2 - DIP_S)) & (t < s2) & ok] = p - dip
    return y
def ready(y): return y * min(1., .98 / np.abs(y).max())
def build(V, T, S, reader, dip, rounds=4):
    """asks the reader after every round; a note started early is held later, a note started late gets the 1.2 softening before it. Keeps the best round of each note"""
    N = whole(T); n = len(N); w, k = np.zeros(n), np.zeros(n); bw, bk, best = w.copy(), k.copy(), np.full(n, 9.); on = N[:, 0]
    def sound(w, k): return ready(V.make(line(V, N, S, w, dip))) * H.gain(k, on, len(V.x))
    for _ in range(rounds):
        e = H.errors(reader(sound(w, k)), N); up = np.abs(e) < best; best = np.where(up, np.abs(e), best); bw, bk = np.where(up, w, bw), np.where(up, k, bk)
        far = (np.abs(e) > .015) & (np.abs(e) < 1); w = np.where(far, np.clip(w - .8 * e, 0, LATEST), w); k = np.where(far & (e > 0) & (w == 0), np.clip(k - .7 * e / .06, -1, 1), np.where(far & (e < 0) & (w >= LATEST), np.clip(k - .7 * e / .06, -1, 1), k))
    y = sound(bw, bk); return y, reader(y), bw, bk
def practice(i, m, half):
    import torch; torch.set_num_threads(1)
    for kind, d in jobs()[half::2][i::m]:
        f = O11 / f"p{half}_{kind}_{d.name}.json"; q = json.loads((C / f"{kind}_{d.name}.json").read_text())
        if f.is_file(): continue
        x = load2(d); V = Voice(x, H.SR); T = AR(q["inside"]); S = np.ones(len(T), bool); f.write_text(json.dumps({n: build(V, T, S, H.next_reader, dip)[1].tolist() for n, dip in (("wait", 0), ("wait + dip", 1))})); print(f.stem, flush=True)
def load2(d): x, sr = H._load(d / "input.wav"); x = H._to_rate(x, sr); return x * min(1., .98 / np.abs(x).max())
def score3(half):
    from better_search import held
    Q = [{**json.loads((C / p.name[3:]).read_text()), **json.loads((D / p.name[3:]).read_text()), **json.loads(p.read_text())} for p in sorted(O11.glob(f"p{half}_*.json"))]; rng = np.random.default_rng(0)
    for kind in ("hum", "sung", "new singers"):
        Z = [q for q in Q if q["kind"] == ("hum" if kind == "hum" else "sung") and (kind != "new singers" or held(q["name"]))]; LL = [[written(q["name"].rsplit("_", 0)[0], q["labels"][0])[0]] if kind == "hum" else [whole(l) for l in q["labels"][1:]] for q in Z]; who = [q["name"][:3] if kind == "hum" else q["name"] for q in Z]; P = sorted(set(who)); print(f"\n{kind} {len(Z)}")
        F = lambda k: np.array([np.mean([f1(whole(q[k]), l) for l in ls]) for q, ls in zip(Z, LL)]); b = F("ours")
        for k in ("before", "ours", "steady + shape, our notes", "wait", "wait + dip", "inside"):
            v = F(k); g = np.array([(v - b)[[w == p for w in who]].mean() for p in P]); h = w_ = 0
            for q, ls in zip(Z, LL): a, c = hit(whole(q["ours"]), ls[0]), hit(whole(q[k]), ls[0]); h += (c & ~a).sum(); w_ += (a & ~c).sum()
            s = np.mean([split(q[k], ls[0]) for q, ls in zip(Z, LL)], 0); print(f"  {k:27s} {v.mean():5.1f} | by person {g.mean():+5.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)} | helped {h} harmed {w_} | split {s[0]:.0f}% joined {s[1]:.0f}%")
if __name__ == "__main__":
    if sys.argv[1] == "run": practice(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "score": score3(int(sys.argv[2]))
