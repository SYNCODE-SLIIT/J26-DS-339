"""Stricter lining up: whole notes with the song's rhythm at one speed, not free bending. python tools/race_strict.py SINGER ; then: all
Judge of the ruler: the right song must fit clearly better than wrong songs, and scores against wrong songs must be low."""
from race_today import right, hold, tuning, tunes, SPLIT, OUT, STEP
import json, sys, numpy as np
SPEED = 2. ** np.arange(-1.2, 1.21, .3); LAM, LEAP, OMIT, CAP, DM = 3.0, 12.0, 5.0, 2.0, 36

def merged(T): k = np.r_[True, np.diff(T[:, 2]) != 0]; o = T[k, 0]; return T[k, 2], np.clip(np.r_[np.diff(o), T[-1, 1]], .08, 4.)

def strict(c, T, fine):
    """c: semitones per step with nan for silence. Returns cost a step and the correct height at every step."""
    P, L = merged(T); n, m = len(c), len(P); ok = np.isfinite(c); y = np.where(ok, c, 0.) + fine; d0 = np.arange(1, DM + 1); best = None
    # possible heights: the ones where the most sung steps sit on the tune's most used notes; tried coarsely first
    hs = np.arange(-36, 37); use = np.bincount(P.astype(int), minlength=128) / m; hist = np.bincount(np.clip(np.round(y[ok]).astype(int), 0, 127), minlength=128) / ok.sum(); fit = [np.sqrt(np.convolve(hist, [.25, .5, .25], "same")[np.clip(np.arange(128) - h, 0, 127)] * use).sum() for h in hs]
    for h in hs[np.argsort(fit)[-7:]]:
        dev = np.where(ok[:, None], np.minimum(CAP, np.abs(y[:, None] + h - P[None])), 0.); S = np.vstack([np.zeros(m), np.cumsum(dev, 0)]); Rh = LAM * np.minimum(1.5, np.abs(np.log2(d0[:, None, None] * STEP / (L[None, :, None] * SPEED[None, None])))); E = np.full((n + 1, m, len(SPEED)), 1e9); B = np.zeros((n + 1, m, len(SPEED)), np.int32); G = np.full((n + 1, len(SPEED)), 1e9); A = np.zeros((n + 1, len(SPEED)), int); G[0] = 0
        for i in range(1, n + 1):
            q = min(i, DM); k = i - d0[:q]; seg = (S[i][None] - S[k])[:, :, None] + Rh[:q]; p1 = np.full((q, m, len(SPEED)), 1e9); p1[:, 1:] = E[k, :-1]; p2 = np.full_like(p1, 1e9); p2[:, 2:] = E[k, :-2] + OMIT; p3 = np.broadcast_to((G[k] + np.where(k[:, None] > 0, LEAP, 0))[:, None], p1.shape); w = np.stack([p1, p2, p3]); wi = w.argmin(0); v = w.min(0) + seg; di = v.argmin(0); J, K = np.indices(di.shape); E[i] = v[di, J, K]; B[i] = di * 3 + wi[di, J, K]; G[i] = E[i].min(0); A[i] = E[i].argmin(0)
        s = int(G[n].argmin())
        if best is None or G[n, s] < best[0]:
            i, j, out, seg = n, int(A[n, s]), np.zeros(n), np.zeros(n, int); z = 0
            while i > 0:
                b = int(B[i, j, s]); d = b // 3 + 1; out[i - d:i] = P[j] - h - fine; seg[i - d:i] = z; z += 1; i -= d; t = b % 3; j = (j - 1 if t == 0 else j - 2 if t == 1 else int(A[i, s]))
            best = (float(G[n, s]), out, seg)
    return best[0] / ok.sum(), np.where(ok, best[1], np.nan), best[2]

def scores(a, c, T, t, seg):
    from scipy.signal import medfilt
    ok = np.isfinite(T); c, T, t, seg = c[ok], T[ok], t[ok], seg[ok]; f = tuning(c); own = np.zeros(len(c))
    for q in np.unique(seg): own[seg == q] = np.round(np.median(c[seg == q]) + f)
    pl = hold(t, a["on"], a["off"], np.round(np.array(a["semis"]) + tuning(np.array(a["semis"])))) if len(a["on"]) else np.full(len(t), np.nan)
    return dict(app=float(right(hold(t, a["on"], a["off"], a["app"]), T).mean()) if len(a["on"]) else 0., plain=float(right(pl, T).mean()), step=float(right(np.round(medfilt(c, 5) + f), T).mean()), edges=float(right(own, T).mean()))

DECOYS = 7
def job(o):
    from bpdr_sts.full_speed import full_speed; full_speed()
    s = o["singer"]; assert s in SPLIT["build"]; G = tunes(); rng = np.random.default_rng(int(o["q"].split("_")[1])); a = {x["q"]: x for x in json.loads((OUT / f"read_{s}.json").read_text())}[o["q"]]
    c = np.array(o["sung"], float); i = np.flatnonzero(np.isfinite(c)); c = c[i[0]:i[-1] + 1]; t = (np.array(o["t"]) + STEP / 2)[i[0]:i[-1] + 1]; f = tuning(c[np.isfinite(c)]); own = [strict(c, G[o["song"]], f + d) for d in (-.25, 0, .25)]; fits = [strict(c, G[w], f) for w in rng.choice([i for i in G if i != o["song"]], DECOYS, False)]; b = min(own, key=lambda q: q[0])
    return dict(q=o["q"], s=s, song=o["song"], rank=int(1 + sum(x[0] < own[1][0] for x in fits)), cost=float(own[1][0]), next=float(min(x[0] for x in fits)), right=scores(a, c, b[1], t, b[2]), wrong={k: float(np.mean([scores(a, c, x[1], t, x[2])[k] for x in fits])) for k in ("app", "plain", "step", "edges")}, decoys=[dict(true=[None if np.isnan(v) else float(v) for v in x[1]], seg=x[2].tolist()) for x in fits], t=t.tolist(), sung=[None if np.isnan(x) else float(x) for x in c], true=[None if np.isnan(x) else float(x) for x in b[1]], seg=b[2].tolist())

if __name__ == "__main__":
    if sys.argv[1] == "run":
        from multiprocessing import Pool
        J = sorted((o for s in SPLIT["build"] for o in json.loads((OUT / f"truth_{s}.json").read_text())), key=lambda o: -len(o["sung"]))
        (OUT / 'parts2').mkdir(exist_ok=True); J = [o for o in J if not (OUT / 'parts2' / (o['q'] + '.json')).is_file()]
        with Pool(4) as P:
            for r in P.imap_unordered(job, J, chunksize=1): (OUT / 'parts2' / (r['q'] + '.json')).write_text(json.dumps(r))
        R = [json.loads(p.read_text()) for p in (OUT / 'parts2').glob('*.json')]
        [(OUT / f"strict_{s}.json").write_text(json.dumps(sorted((r for r in R if r["s"] == s), key=lambda r: r["q"]))) for s in SPLIT["build"]]; print(len(R), "done")
    else:
        R = [r for s in SPLIT["build"] for r in json.loads((OUT / f"strict_{s}.json").read_text())]
        for n, Q in (("all", R), ("right song first of 8", [r for r in R if r["rank"] == 1]), ("clearly first (10% better)", [r for r in R if r["cost"] < .9 * r["next"]])):
            print(f"{n}: {len(Q)} of {len(R)}", {k: (round(100 * np.mean([r["right"][k] for r in Q]), 1), "wrong song", round(100 * np.mean([r["wrong"][k] for r in Q]), 1)) for k in ("app", "plain", "step", "edges")})
