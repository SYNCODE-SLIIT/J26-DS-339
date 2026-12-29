"""Where nobody sings, the handed-on file is made truly silent. In a quiet room the next part's reader takes the last bit of noise for very low notes that nobody sang.
Silencing pauses is a known, simple step (a gate). Ours keeps every note we heard, and is taken back when the reader does not hear our notes at least as well. People never hear it."""
from __future__ import annotations
from typing import Tuple
import numpy as np
from scipy.ndimage import binary_closing, binary_opening

LOWEST, SHORT, HOLE, DOWN = 65., .08, .06, .01      # a voice: above 65 Hz, 80 ms or longer, holes under 60 ms filled, at most 40 dB below the loud parts
BEFORE, AFTER, FADE = .12, .08, .015                # kept before and after the voice (consonants, breath), and the fade: seconds

def sings(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    from .engine.decomposition import extract_f0_independent
    t, f, v = extract_f0_independent(x.astype(np.float32), sr)[:3]; h = float(np.median(np.diff(t))); n = int(h * sr); v = np.asarray(v, bool) & (np.nan_to_num(f) > LOWEST)
    if not v.any(): return t, v
    L = np.array([np.sqrt(np.mean(x[max(0, int(a * sr) - n): int(a * sr) + n] ** 2) + 1e-12) for a in t]); v &= L > np.percentile(L[v], 90) * DOWN
    return t, binary_opening(binary_closing(np.pad(v, 9), np.ones(round(HOLE / h) | 1))[9:-9], np.ones(round(SHORT / h) | 1))
def quiet(x: np.ndarray, sr: int, T: np.ndarray) -> np.ndarray:
    """x with silent pauses, same length. T: start and length of the notes we heard; they always stay"""
    t, v = sings(x, sr); d = np.diff(np.r_[0, v.astype(int), 0]); s = np.arange(len(x)) / sr; g = np.zeros(len(x))
    for a, b in [(t[i], t[j - 1]) for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))] + [(a, a + n) for a, n in T[:, :2]]: g = np.maximum(g, np.clip(np.minimum((s - a + BEFORE + FADE) / FADE, (b + AFTER + FADE - s) / FADE), 0, 1))
    return x * g if g.any() else x
