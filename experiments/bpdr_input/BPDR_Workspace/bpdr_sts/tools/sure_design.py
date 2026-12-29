"""Design only (half 0): which construction makes the fixed reader hear our notes? python tools/sure_design.py run PART OF | score"""
from sure_notes import *
O12 = R / "results/sure_design"; O12.mkdir(exist_ok=True)
WAYS = {"wait+dip": (0, .07, 1, 0), "quiet": (40, .07, 1, 0), "quiet, dip .11": (40, .11, 1, 0), "quiet, dip .11 of 2": (40, .11, 2, 0), "quiet, dip .11 soft": (40, .11, 1, 12), "quiet, break .10": (40, .10, 0, 40)}
def soft(V, parts):
    t = np.arange(int(len(V.x) / H.SR / .002) + 2) * .002; g = np.zeros(len(t))
    for a, b, d in parts:
        if b > a: g = np.minimum(g, -d * np.clip(np.minimum((t - a + .008) / .016, (b - t + .008) / .016), 0, 1))
    return 10 ** (np.interp(np.arange(len(V.x)) / H.SR, t, g) / 20)
def build2(V, T, S, reader, way, rounds=4):
    db, long, deep, hush = WAYS[way]; N = whole(T); n = len(N); on = N[:, 0]; end = N[:, 0] + N[:, 1]; gap = np.r_[True, on[1:] - end[:-1] > GAP]; w, k = np.zeros(n), np.zeros(n); bw, bk, best = w.copy(), k.copy(), np.full(n, 9.); t = V.tp; ok = np.isfinite(V.m)
    rep = [i for i in range(1, n) if S[i] and S[i - 1] and N[i, 2] == N[i - 1, 2] and not gap[i]]
    def sound(w, k):
        y = V.m.copy()
        for i in np.flatnonzero(S): y[(t >= on[i] + min(w[i], .5 * N[i, 1])) & (t < end[i]) & ok] = N[i, 2]
        for i in rep: y[(t >= max(on[i - 1] + .4 * N[i - 1, 1], on[i] - long)) & (t < on[i]) & ok] = N[i, 2] - deep
        P = [(max(on[i - 1] + .4 * N[i - 1, 1], on[i] - long), on[i], hush) for i in rep] if hush else []
        if db: P += [(on[i] - .15, on[i] + min(w[i], .5 * N[i, 1]), db) for i in np.flatnonzero(S & gap) if w[i] > 0]
        return ready(V.make(y)) * H.gain(k, on, len(V.x)) * soft(V, P)
    for _ in range(rounds):
        e = H.errors(reader(sound(w, k)), N); up = np.abs(e) < best; best = np.where(up, np.abs(e), best); bw, bk = np.where(up, w, bw), np.where(up, k, bk)
        far = (np.abs(e) > .015) & (np.abs(e) < 1); w = np.where(far, np.clip(w - .8 * e, 0, LATEST), w); k = np.where(far & (((e > 0) & (w == 0)) | ((e < 0) & (w >= LATEST))), np.clip(k - .7 * e / .06, -1, 1), k)
    y = sound(bw, bk); return y, reader(y), bw, bk
def some(): J = jobs()[0::2]; h = [j for j in J if j[0] == "hum"]; s = [j for j in J if j[0] == "sung"]; return h[::3] + s[::2]
def run4(i, m):
    import torch; torch.set_num_threads(1)
    for kind, d, way in [(*j, w) for j in some() for w in WAYS][i::m]:
        f = O12 / f"{kind}_{d.name}_{list(WAYS).index(way)}.json"
        if f.is_file(): continue
        x = load2(d)[: 10 * H.SR]; T = AR(json.loads((C / f"{kind}_{d.name}.json").read_text())["inside"]); T = T[T[:, 0] + T[:, 1] < 10]
        if len(T) > 2: f.write_text(json.dumps(build2(Voice(x, H.SR), T, np.ones(len(T), bool), H.next_reader, way)[1].tolist()))
def score4():
    for kind in ("hum", "sung"):
        print(kind)
        for w, way in enumerate(WAYS):
            r = []
            for kd, d in some():
                f = O12 / f"{kd}_{d.name}_{w}.json"
                if kd != kind or not f.is_file(): continue
                q = json.loads((C / f"{kd}_{d.name}.json").read_text()); a = whole(json.loads(f.read_text())); a = a[a[:, 0] < 9.8]; N = whole(q["inside"]); N = N[N[:, 0] + N[:, 1] < 10]; l = written(q["name"].rsplit("_", 0)[0], q["labels"][0])[0] if kind == "hum" else whole(q["labels"][1]); l = l[l[:, 0] < 9.8]; u = whole(q["ours"]); u = u[u[:, 0] < 9.8]; r.append([f1(a, N), f1(a, l), f1(u, N), f1(u, l), f1(N, l)])
            r = np.mean(r, 0); print(f"  {way:22s} hears our notes {r[0]:.1f} (1.2: {r[2]:.1f}) | true notes {r[1]:.1f} (1.2: {r[3]:.1f}, our notes {r[4]:.1f})")
if __name__ == "__main__": run4(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else score4()
