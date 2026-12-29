"""Correct notes for the build singers: the pitch LINE (every 80 ms, no note finder) is followed along the song's written tune. python tools/race_truth.py SINGER | all
Checks itself: the right song should fit better than the other 207."""
import sys
from race_score import *
STEP, H = .08, np.arange(-36, 37.); GO, JUMP, CAP = .6, 1.8, 2.0

def follow(c, T, fine, back=True):
    """c semitones per step (voiced steps only). One height for the whole recording, any place in the tune. Costs: distance (at most CAP), going to the next note, jumping over a note. Repeated notes of one height count as one."""
    P = T[:, 2]; keep = np.r_[True, np.diff(P) != 0]; P = P[keep]; n, m, K = len(c), len(P), len(H); D0 = lambda i: np.minimum(CAP, np.abs(c[i] + fine + H[None] - P[:, None])); C = D0(0); B = np.zeros((n, m, K), np.int8)
    for i in range(1, n):
        a = C; b = np.full_like(C, 1e9); b[1:] = C[:-1] + GO; e = np.full_like(C, 1e9); e[2:] = C[:-2] + JUMP; f = np.broadcast_to(C.min(0) + 6., C.shape); q = np.minimum(np.minimum(a, b), np.minimum(e, f))
        if back: B[i] = np.select([a <= q, b <= q, e <= q], [0, 1, 2], 3)
        if back and (B[i] == 3).any(): J = C.argmin(0); Js[i] = J
        C = q + D0(i)
    j, k = np.unravel_index(int(C.argmin()), C.shape); cost = float(C[j, k]) / n
    if not back: return cost
    out = np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        out[i] = j
        if i: w = int(B[i, j, k]); j = j - w if w < 3 else int(Js[i][k])
    return cost, P[out] - H[k] - fine, out, float(H[k] + fine)                # correct notes at the height the person sang
Js = {}

def contour(p):
    import serve_review as S
    x, sr, t, f0, v = S._load_voice(p, "hum or sing"); ok = np.asarray(v, bool) & np.isfinite(f0); g = np.arange(0, t[-1], STEP); c = np.full(len(g), np.nan); m = 69 + 12 * np.log2(np.where(ok, f0, 440.) / 440)
    for i, a in enumerate(g):
        q = ok & (t >= a) & (t < a + STEP)
        if q.sum() >= 4: c[i] = np.median(m[q])
    return g, c
def tuning(c): z = np.exp(2j * np.pi * c).mean(); return -np.angle(z) / 2 / np.pi

def one(s):
    from bpdr_sts.full_speed import full_speed; full_speed(); O = []
    assert s in SPLIT["build"]; T = tunes()
    for p in sorted((D / "build").glob(f"query_*_{s}_*.wav")):
        g, c = contour(p); ok = np.isfinite(c); y, song = c[ok], int(p.stem.split("_")[3]); fs = tuning(y)
        F = [min((follow(y, T[i], fs + d, False), d) for d in (0,)) for i in T]; r = 1 + sum(a < F[song - 1] for a in F); best = min((follow(y, T[song], fs + d)[0], d) for d in (-.3, 0, .3))[1]; cost, true, idx, h = follow(y, T[song], fs + best); full = np.full(len(c), np.nan); full[ok] = true
        O.append(dict(q=p.stem, singer=s, song=song, rank=int(r), cost=round(cost, 3), others=round(float(np.median([a[0] for a in F])), 3), notes=int(1 + (np.diff(idx) != 0).sum()), t=g.tolist(), sung=[None if np.isnan(x) else round(float(x), 3) for x in c], true=[None if np.isnan(x) else round(float(x), 3) for x in full]))
    (OUT / f"truth_{s}.json").write_text(json.dumps(O)); print(s, "rank of the right song", [o["rank"] for o in O], "cost", round(np.mean([o["cost"] for o in O]), 2), "other songs", round(np.mean([o["others"] for o in O]), 2), "notes", [o["notes"] for o in O], flush=True)
if __name__ == "__main__": one(sys.argv[1])
