"""Takes short clicks (a clock, a tap) out of a voice recording. A median over time keeps steps, so note starts stay where they are.
Known signal processing, no novelty. Settings chosen in Repair 2a of PLAN.md."""
from typing import Tuple
import numpy as np
from scipy.ndimage import binary_dilation, median_filter
from scipy.signal import istft, stft
JUMP, SHARE, SPAN_S = 4., .5, .12
def remove(x: np.ndarray, sr: int, jump: float = None, share: float = None) -> Tuple[np.ndarray, int]:
    """sound without clicks, and how many clicks were found (0 = the very same sound comes back)"""
    jump, share = jump or JUMP, share or SHARE; n = int(2 ** round(np.log2(.023 * sr))); hop = n // 4
    if len(x) < 8 * n: return x, 0
    f, _, Z = stft(np.asarray(x, np.float64), sr, nperseg=n, noverlap=n - hop); S = np.abs(Z) + 1e-9; k = int(SPAN_S * sr / hop) // 2 * 2 + 1; M = median_filter(S, (1, k), mode="nearest"); high = (f >= 2000) & (f <= min(12000, .45 * sr))
    hit = (S[high] > jump * M[high]).mean(0) > share; e = np.flatnonzero(np.diff(np.r_[0, hit, 0])); runs = [(a, b) for a, b in zip(e[::2], e[1::2]) if (b - a) * hop / sr <= .06]
    if not runs: return x, 0
    bad = np.zeros(S.shape[1], bool); [bad.__setitem__(slice(a, b), True) for a, b in runs]; bad = binary_dilation(bad, iterations=2); Z = np.where(bad & (S > 1.5 * M), Z * M / S, Z); y = istft(Z, sr, nperseg=n, noverlap=n - hop)[1]; y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]; return y.astype(np.asarray(x).dtype), len(runs)
