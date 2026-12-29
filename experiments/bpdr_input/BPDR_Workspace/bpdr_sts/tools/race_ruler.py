"""Direct check of the ruler on HumTrans hums whose notes are known: the tune is hidden between other tunes, its rhythm shaken by 20%, and the hum optionally made worse. How much of the time are the recovered notes the known ones?"""
import race_strict as X
from race_strict import *
def job(q):
    from bpdr_sts.full_speed import full_speed; full_speed()
    import bpdr_frames as B
    from pilot_takes_parts import bad
    i, k, others, how = q; z = B.load(k); rng = np.random.default_rng(i); T = np.array(z["T"], float); t, f, v = z["t"], z["f"], z["v"].astype(bool) & np.isfinite(z["f"]) & (np.nan_to_num(z["f"]) > 0); g = np.arange(0, t[-1], STEP); m = 69 + 12 * np.log2(np.where(v, f, 440.) / 440); c = np.array([np.median(m[w]) if (w := v & (t >= a) & (t < a + STEP)).sum() >= 4 else np.nan for a in g]); mid = g + STEP / 2
    n = np.searchsorted(T[:, 0], mid, "right") - 1; known = np.where((n >= 0) & (mid < T[np.clip(n, 0, None), 1]), T[np.clip(n, 0, None), 2], np.nan)
    if how: e = rng.normal(0, .5, len(T)); c = c + np.where(n >= 0, e[np.clip(n, 0, None)], 0)
    ok0 = np.flatnonzero(np.isfinite(c)); c, known, n = (x[ok0[0]:ok0[-1] + 1] for x in (c, known, n)); song = []; at = 0.
    for o in (*others[:2], k, *others[2:]):
        U = T if o == k else np.array(B.load(o)["T"], float); d = np.r_[np.diff(U[:, 0]), U[-1, 1] - U[-1, 0]] * np.exp(rng.normal(0, .2, len(U))); on = at + np.r_[0, np.cumsum(d)[:-1]]; song.append(np.c_[on, d, U[:, 2]]); at = on[-1] + d[-1]
    cost, tr, seg = strict(c, np.vstack(song), tuning(c[np.isfinite(c)])); u = np.isfinite(tr) & np.isfinite(known); got = right(tr[u], known[u]); rd = np.abs(c[u] - tr[u]); true_off = [abs(np.median((c - known)[(n == j) & u]) - np.median((c - known)[u])) for j in np.unique(n[u]) if ((n == j) & u).sum() >= 2]; rec_off = [abs(np.median((c - tr)[(seg == j) & u])) for j in np.unique(seg[u]) if ((seg == j) & u).sum() >= 2]
    return how, float(got.mean()), float(np.mean(np.array(true_off) > .5)), float(np.mean(np.array(rec_off) > .5))
if __name__ == "__main__":
    import train_key as TK; from multiprocessing import Pool
    K = [r["k"] for r in TK.prepare()]; rng = np.random.default_rng(5); P = list(rng.choice(K, 36, False)); J = [(i, k, [x for x in rng.choice(K, 9) if x.split("_")[1] != k.split("_")[1]][:4], h) for h in (0, 1) for i, k in enumerate(P)]
    with Pool(9) as p: R = p.map(job, J, chunksize=2)
    for h in (0, 1): x = np.array([r[1:] for r in R if r[0] == h]); print("made worse" if h else "as hummed", len(x), "| known note recovered, share of time", (100 * x[:, 0].mean()).round(1), "| lowest quarter", (100 * np.quantile(x[:, 0], .25)).round(1), "| notes >50c off: true", (100 * x[:, 1].mean()).round(1), "measured", (100 * x[:, 2].mean()).round(1))
