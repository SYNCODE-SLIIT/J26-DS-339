"""Takes steady background noise (fan, hiss, hum of a machine, rain) out of what PEOPLE hear. Never used for accepted.wav.
A plain, known spectral filter: the noise is learned from the moments between the notes, then every frequency is turned down where it is not clearly louder than that noise.
Ready-made speech cleaners were tried first (DPDFNet): they took clean hums for noise (tools/noise_check.py). This filter cannot do that, but it also cannot remove other voices, music or single knocks."""
from __future__ import annotations
from typing import Tuple
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft
from .handover import SR
N, HOP = 1024, 256
FLOOR = 10 ** (-20 / 20)                # noise is turned down by at most 20 dB; silence would sound unnatural
OVER = 2.                               # how far a frequency must stand out from the noise (power)
LOSS, SHARE = 6., .03                   # at most 3% of the voice may get more than 6 dB softer

def _level(x: np.ndarray) -> np.ndarray: n = len(x) // 441; return 10 * np.log10((x[: n * 441].reshape(n, 441) ** 2).mean(1) + 1e-10)
def lost(x: np.ndarray, y: np.ndarray, T: np.ndarray) -> float:
    """share of the voice (inside notes, or the loud moments when no notes are known; 20 ms steps) that got more than LOSS dB softer"""
    a, b = _level(x), _level(y); t = (np.arange(len(a)) + .5) * 441 / SR; v = a > np.percentile(a, 90) - (15 if len(T) else 8)
    if len(T): v &= np.any([(t > s + .03) & (t < s + d - .03) for s, d, _ in T], 0)
    return float(np.mean((a - b)[v] > LOSS)) if v.any() else 0.
def noise_of(P: np.ndarray, t: np.ndarray, T: np.ndarray) -> np.ndarray:
    """typical noise power at every frequency, from the gaps between notes; with too little gap, from the quietest moments of each frequency"""
    gap = np.ones(len(t), bool)
    for a, d, _ in T: gap &= ~((t > a - .08) & (t < a + d + .2))
    whole = 10 * np.log10(P.sum(0) + 1e-12); gap &= whole < np.percentile(whole, 90) - 8                # a breath or a missed note is not noise
    if gap.sum() >= 12: return np.percentile(P[:, gap], 75, axis=1) / 1.2
    return np.minimum(np.percentile(P, 5, axis=1) * 2, np.percentile(P[:, whole <= np.percentile(whole, 5)], 50, axis=1) / .69)
def always(P: np.ndarray) -> np.ndarray:
    """power that is there nearly all the time at a frequency, also under the notes (a machine's tone). A tune moves, so its own tones are not in it"""
    return 1.5 * np.percentile(gaussian_filter1d(P, 8., axis=1), 10, axis=1)
def clean(x: np.ndarray, T: np.ndarray = np.zeros((0, 3)), strong: bool = False) -> Tuple[np.ndarray, str]:
    """T: start, length, pitch of the notes (may be empty). Same length and timing. `strong`: for our models only, never for people. Returns the sound and "cleaned", "left as it was" or "failed: ..." """
    x, T = np.asarray(x, float), np.asarray(T, float).reshape(-1, 3)
    if len(x) < 4 * N or np.abs(x).max() < 1e-4: return x, "left as it was"
    try:
        z = sosfiltfilt(butter(3, 60, "high", fs=SR, output="sos"), x); _, t, S = stft(z, SR, nperseg=N, noverlap=N - HOP); P = np.abs(S) ** 2; gaps = noise_of(P, t, T); near = gaussian_filter1d(gaussian_filter1d(P, 1., axis=1), .7, axis=0)      # smoothed, so that single specks of noise do not ring
        for Q in (np.maximum(gaps, always(P)), gaps):                                                   # the stronger one first
            g = np.sqrt(np.clip(1 - (4. if strong else OVER) * gaussian_filter1d(Q, 1.)[:, None] / (near + 1e-14), 0, 1)); g = np.maximum(gaussian_filter1d(g, .8, axis=1), .01 if strong else FLOOR)
            y = istft(S * g, SR, nperseg=N, noverlap=N - HOP)[1]; y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
            if np.isfinite(y).all() and (strong or lost(x, y, T) <= SHARE): return y, "cleaned"
    except Exception as e: return x, f"failed: {type(e).__name__}: {e}"
    return x, "left as it was"
