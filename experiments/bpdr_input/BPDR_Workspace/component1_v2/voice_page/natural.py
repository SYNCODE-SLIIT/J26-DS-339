"""The listening voice, closer to the person: their own sound waves are moved (Praat's overlap-add, a known tool), not rebuilt by a synthesiser.
Each note is moved as a whole to its semitone, so its own small slides and wobble stay. Same length and timing. Never handed on.

tones: what the next part's reader heard, as simple tones. Only for listening."""
from __future__ import annotations
import numpy as np
SR = 22050
KEEP = .6                               # how much of the movement inside a note stays; long slides are made smaller, not flat

def moved(x: np.ndarray, T: np.ndarray, keep: float = KEEP) -> np.ndarray:
    """T: start, length, wanted pitch (semitones) of each note"""
    import parselmouth as pm
    from parselmouth.praat import call
    x = np.asarray(x, float); s = pm.Sound(x, SR); M = call(s, "To Manipulation", .01, 65, 700); P = call(M, "Extract pitch tier"); n = int(call(P, "Get number of points"))
    if n < 5 or not len(T): return x
    t = np.array([call(P, "Get time from index", i + 1) for i in range(n)]); p = 69 + 12 * np.log2(np.array([call(P, "Get value at index", i + 1) for i in range(n)]) / 440); c, q = np.full(n, np.nan), np.full(n, np.nan)
    for a, d, w in T:
        k = (t >= a) & (t < a + d); m = k & (t >= a + .2 * d) & (t < a + .9 * d); m = m if m.any() else k
        if m.any(): c[k] = np.median(p[m]); q[k] = np.round(w)
    has = np.isfinite(q)
    if not has.any(): return x
    new = p.copy(); r = np.where(has, p - np.where(has, c, 0), 0); r = np.sign(r) * np.minimum(np.abs(r), 12); wide = 1.5; r = keep * np.where(np.abs(r) <= wide, r, np.sign(r) * (wide + .3 * (np.abs(r) - wide))); new[has] = (q + r)[has]
    step = np.where(has, new - p, 0.); g = np.arange(int(len(x) / SR / .005) + 1) * .005; raw = np.interp(g, t, step); w = np.hanning(13); w /= w.sum(); step = np.interp(t, g, np.convolve(np.pad(raw, 6, mode="edge"), w, "valid"))      # no hard edge between two notes
    Q = call("Create PitchTier", "p", 0, len(x) / SR)
    for a, h in zip(t, 440 * 2 ** ((p + step - 69) / 12)): call(Q, "Add point", float(a), float(h))
    call([Q, M], "Replace pitch tier"); y = call(M, "Get resynthesis (overlap-add)").values[0]; y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
    return y

def pleasant(x: np.ndarray, T: np.ndarray, keep: float = KEEP) -> np.ndarray:
    from . import better as B
    y = moved(x, T, keep); on = np.zeros(len(y), bool)
    for a, d, _ in T: on[int(a * SR): int((a + d) * SR)] = True
    y = B.M._room(B._even_notes(y, on).astype(np.float32), SR, .04).astype(float); y = y * (.1 / max(B.loud(y), 1e-6)); return y * min(1., .93 / max(float(np.abs(y).max()), 1e-9))

def tones(notes: np.ndarray, n: int) -> np.ndarray:
    """start, length, semitone of each note -> n samples"""
    y = np.zeros(n)
    for a, d, m in np.asarray(notes, float).reshape(-1, 3):
        i, j = max(0, int(a * SR)), min(n, int((a + d) * SR)); t = np.arange(max(0, j - i)) / SR; f = 440 * 2 ** ((m - 69) / 12)
        if len(t) > 200: y[i:j] += sum(np.sin(2 * np.pi * k * f * t) / k ** 1.3 for k in range(1, 9) if k * f < 9000) * np.minimum(1, np.minimum(t / .012, (t[-1] - t) / .03)) * np.exp(-.8 * t)
    return .22 * y / max(1., float(np.abs(y).max()) / 2.2)
