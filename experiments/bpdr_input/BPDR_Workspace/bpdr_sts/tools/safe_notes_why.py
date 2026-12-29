"""Diagnosis only, after the fail: how much room does each measure leave? Same arms with the TRUE key given. python tools/safe_notes_why.py"""
from safe_notes_band import *
P = pieces(); BC = {k: v for p in O.glob("band_chroma_?.pkl") for k, v in pickle.loads(p.read_bytes()).items()}
half = np.arange(len(P)) % 2; grid = np.r_[.5:6.01:.1]; Ts = {h: grid[np.argmin([-np.mean([np.log(soft(r["p"], t)[r["true"]]) for r, x in zip(P, half) if x != h]) for t in grid])] for h in (0, 1)}
def score(q, full, names):
    for r, h in zip(P, half): r["q"] = q(r, h)
    E, who, true, B = arms(P, Ts, full, BC); row = np.arange(len(who))[:, None]
    for n in names: C, k = E[n]; print(f"  {full:.0%} {n:26s} scale {100 * ((1 - SCALE[true[:, None], C]) * k).sum() / k.sum():5.1f}  band {100 * (B[row, C] * k).sum() / k.sum():5.1f}")
for full in (1., .85, .7):
    print("true key given"); score(lambda r, h: np.eye(12)[r["true"]], full, ["thirds dropped evenly", "SUNG SHARE", "B risk, own chords"]); print("system's doubt"); score(lambda r, h: soft(r["p"], Ts[h]), full, ["SUNG SHARE", "B risk, own chords"])
C = np.concatenate([np.array([np.argsort(np.argsort(BC[r["k"]][:, int(t * 11025 / 1024):int((t + 2) * 11025 / 1024) + 1].mean(1))) < 5 for t in r["at"]]) for r in P]); T = np.concatenate([np.full(len(r["at"]), r["true"]) for r in P]); s = SCALE[T] > 0
print("notes weak in the band: inside the scale", round(100 * C[s].mean(), 1), "outside", round(100 * C[~s].mean(), 1))
