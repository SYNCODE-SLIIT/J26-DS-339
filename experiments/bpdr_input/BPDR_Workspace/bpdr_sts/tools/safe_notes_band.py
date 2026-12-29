"""Attack on SAFE NOTES: more simple rivals, and the real band's sound as a second judge. Rules in PLAN.md.
python tools/safe_notes_band.py sound PART OF | report"""
import librosa
from safe_notes import *
def sound(part, of):
    q = O / f"band_chroma_{part}.pkl"; out = {}
    for v in voices()[0][part::of]:
        x, sr = librosa.load(VD / f"{v['k']}_band.flac", sr=11025); tu = float(librosa.estimate_tuning(y=x, sr=sr)); out[v["k"]] = librosa.feature.chroma_cqt(y=x, sr=sr, hop_length=1024, tuning=tu, norm=None, n_octaves=6).astype(np.float32)
    q.write_bytes(pickle.dumps(out)); print(part, len(out))
def arms(P, Ts, full, BC):
    """every arm: (chords, share of each note kept). Same number of notes everywhere."""
    hot = lambda p: np.eye(12)[p.argmax()]; cx, cy, rx, ry, su, dg, wx, sh, who, T_, B_, true = ([] for _ in range(12))
    for r in P:
        q = r["q"]; a, _ = chords(r["W"], hot(q)); b, risk = chords(r["W"], q); n = len(a); cx.append(a); cy.append(b); rx.append(risk[a]); ry.append(risk[b]); su.append(np.full((n, 1), q.max())); dg.append(np.isin((a - q.argmax()) % 12, (5, 11))); wx.append(np.take_along_axis(r["W"], a, 1)); sh.append(r["W"].mean(0)[a]); who.append(np.full(n, r["artist"])); true.append(np.full(n, r["true"]))
        C = BC[r["k"]]; f = 11025 / 1024
        for t in r["at"]: c = C[:, int(t * f):max(int(t * f) + 1, int((t + STEP) * f))].mean(1); B_.append(np.argsort(np.argsort(c)) < 5)
    cx, cy, rx, ry, su, dg, wx, sh = map(np.concatenate, (cx, cy, rx, ry, su, dg, wx, sh)); who, true = map(np.concatenate, (who, true)); j = np.random.default_rng(0).random(cx.shape) * 1e-6; th = np.array([[0, 1, 0]]) * np.ones_like(rx); one = np.ones_like(rx)
    E = {"thirds dropped evenly": (cx, 1 - th * 3 * (1 - full)), "THRESHOLD": (cx, drop(np.where(th > 0, 1 - su + j, -1e9), full)[0]), "FOURTH AND SEVENTH": (cx, drop(np.where(dg, 5 - su, np.where(th > 0, 1 - su, -1e9)) + j, full)[0]), "SILENCE": (cx, drop((1 - su) * one + j, full)[0]), "SUNG ONLY": (cx, drop(np.where(wx <= 0, 5 - su, -wx) + j, full)[0]), "SUNG SHARE": (cx, drop(-sh + j, full)[0]), "A risk, top key's chords": (cx, drop(rx + j, full)[0]), "B risk, own chords": (cy, drop(ry + j, full)[0])}
    return E, who, true, np.array(B_)
def report():
    P = pieces(); BC = {k: v for p in O.glob("band_chroma_?.pkl") for k, v in pickle.loads(p.read_bytes()).items()}; half = np.arange(len(P)) % 2; grid = np.r_[.5:6.01:.1]; Ts = {h: grid[np.argmin([-np.mean([np.log(soft(r["p"], t)[r["true"]]) for r, x in zip(P, half) if x != h]) for t in grid])] for h in (0, 1)}
    for r, h in zip(P, half): r["q"] = soft(r["p"], Ts[h])
    for full in (1., .85, .7):
        E, who, true, B = arms(P, Ts, full, BC); u = np.unique(who); ix = np.random.default_rng(1).integers(0, len(u), (4000, len(u))); row = np.arange(len(who))[:, None]; print(f"\nfullness {full:.0%}, {len(P)} pieces, {len(u)} artists")
        def rate(w, k): a = np.array([(w * k)[who == q].sum() for q in u]); b = np.array([k[who == q].sum() for q in u]); return 100 * a.sum() / b.sum(), 100 * a[ix].sum(1) / np.maximum(b[ix].sum(1), 1e-9)
        for name, bad in (("outside the song's scale", lambda C: 1 - SCALE[true[:, None], C]), ("weak in the real band", lambda C: B[row, C].astype(float))):
            V = {n: rate(bad(C), k) for n, (C, k) in E.items()}; L = list(V); best = min(L[:6], key=lambda n: V[n][0]); print(" ", name, {n: round(float(v[0]), 1) for n, v in V.items()})
            for n in L[6:]: print(f"    {n[0]} against best rival {best}: {V[best][0] - V[n][0]:+.1f} fewer", np.percentile(V[best][1] - V[n][1], [2.5, 97.5]).round(1))
if __name__ == "__main__": torch.set_num_threads(2); sound(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "sound" else report()
