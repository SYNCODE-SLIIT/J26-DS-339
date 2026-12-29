"""How much of a sung tune is left when the same person READS the words? NUS-48E, 12 people, 48 read/sung pairs. Description only, no training.
Written before running: steps between neighbouring sung vowels are compared with steps in the same spoken vowels. A tune can be recovered from the voice alone only if the
direction agrees clearly more often than for the same speech against another song (at least 10 points) AND the step sizes correlate at .3 or more.
Ceiling: another person SINGING the same song. python tools/tune_in_speech.py"""
import difflib, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "datasets/nus48e/nus-smc-corpus_48"; VOW = {"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}
def one(p):
    import parselmouth
    s = parselmouth.Sound(str(p)).convert_to_mono(); f = s.to_pitch_ac(time_step=.01, pitch_floor=65, pitch_ceiling=900); t, h = f.xs(), f.selected_array["frequency"]; out = []
    for l in p.with_suffix(".txt").read_text().split("\n"):
        q = l.split()
        if len(q) < 3 or q[2] in ("sil", "sp"): continue
        a, b = float(q[0]), float(q[1]); v = h[(t >= a + .15 * (b - a)) & (t <= b - .15 * (b - a))]; v = v[v > 0]; out.append((q[2].lower(), a, b, 69 + 12 * np.log2(np.median(v) / 440) if q[2].lower() in VOW and len(v) >= 2 else np.nan))
    return str(p.relative_to(D)), out
def pair(A, B):
    """steps between neighbouring vowels present in both, no pause over 0.6 s between them in A"""
    m = [(i + k, j + k) for i, j, n in difflib.SequenceMatcher(None, [x[0] for x in A], [x[0] for x in B], autojunk=False).get_matching_blocks() for k in range(n) if A[i + k][0] in VOW]; m = [(i, j) for i, j in m if np.isfinite(A[i][3]) and np.isfinite(B[j][3])]
    return np.array([(A[i2][3] - A[i][3], B[j2][3] - B[j][3]) for (i, j), (i2, j2) in zip(m, m[1:]) if i2 - i <= 6 and j2 - j <= 6 and A[i2][1] - A[i][2] < .6]).reshape(-1, 2)
def stat(S):
    big = S[(np.abs(S[:, 1]) >= .8) & (np.abs(S[:, 0]) >= .1)]; ok = (np.abs(S) < 13).all(1); return 100 * (np.sign(big[:, 0]) == np.sign(big[:, 1])).mean(), np.corrcoef(S[ok].T)[0, 1], len(S)
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as E: X = dict(E.map(one, sorted(D.glob("*/*/*.wav"))))
    K = {tuple(Path(k).parts) for k in X}; G = lambda w, k, s: X[str(Path(w) / k / f"{s}.wav")]; who = sorted({k[0] for k in K}); songs = {w: sorted(Path(k[2]).stem for k in K if k[0] == w and k[1] == "read") for w in who}; R = {n: [] for n in ("same song", "wrong song", "other singer")}; rng = np.random.default_rng(0)
    for w in who:
        q = {n: [] for n in R}
        for s in songs[w]:
            P = pair(G(w, "read", s), G(w, "sing", s)); q["same song"].append(P)
            for o in songs[w]:
                if o != s: Z = pair(G(w, "read", o), G(w, "sing", o)); n = min(len(P), len(Z)); q["wrong song"].append(np.c_[P[:n, 0], Z[:n, 1]])
            for v in who:
                if v != w and s in songs[v]: q["other singer"].append(pair(G(v, "sing", s), G(w, "sing", s)))
        for n in R:
            if q[n]: R[n].append(stat(np.concatenate(q[n])))
    for n, v in R.items(): v = np.array(v); b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); print(f"{n:13s} people {len(v)} | same direction {v[:, 0].mean():.1f}% {np.percentile(b[:, 0], [2.5, 97.5]).round(1)} | step correlation {v[:, 1].mean():.2f} {np.percentile(b[:, 1], [2.5, 97.5]).round(2)} | steps {int(v[:, 2].sum())}")
    d = np.array(R["same song"])[:, 0] - np.array(R["wrong song"])[:, 0]; print("same minus wrong song:", d.mean().round(1), np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5]).round(1))
