"""Two simple questions about a take: did the person start again, and did it stop too early? The page only ASKS; a repeat in a song looks just like a new start, so nothing is changed without a yes.
A false start is made silent in place: length and timing stay the same."""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
from .join import filled, follow, pitch, GRID

SR = 22050
PAUSE, FIRST, REST = .6, (1.2, 6.), 1.5     # shortest pause before a new start; how long a false start lasts; the new take is at least this many times as long (seconds, seconds, times)
CLOSE = .5                                   # typical distance between the false start and the new start, in semitones
MOVES = 1.5                                  # a false start must hold a tune: its pitch covers at least this many semitones

def started_again(x: np.ndarray, sr: int = SR) -> Optional[Tuple[float, float]]:
    """(end of the false start, new start) in seconds, or None. Only the first pause that fits"""
    c = pitch(x, sr); v = np.isfinite(c)
    if not v.any(): return None
    i = np.flatnonzero(v); gaps = [(a, b) for a, b in zip(i[:-1], i[1:]) if (b - a) * .01 >= PAUSE]; t0 = i[0]
    for a, b in gaps:
        one, two = c[t0: a + 1], c[b: i[-1] + 1]; d = len(one) * .01
        if not FIRST[0] <= d <= FIRST[1] or len(two) < REST * len(one): continue
        p, q = filled(one), filled(two[: int(1.6 * len(one)) + 60])
        if p[1].sum() * GRID < 1. or q[1].sum() * GRID < 1. or np.subtract(*np.percentile(one[np.isfinite(one)], [90, 10])) < MOVES: continue
        middle = float(np.median(q[0][: len(p[0])]) - np.median(p[0])); best = min(follow(*p, *q, middle + s)[0] for s in np.arange(-3, 3.01, .5))
        if best <= CLOSE: return float((a + 1) * .01), float(b * .01)
    return None
def silence(x: np.ndarray, until: float, sr: int = SR) -> np.ndarray:
    """everything before `until` made silent, with a short fade; same length"""
    t = np.arange(len(x)) / sr; return np.asarray(x, float) * np.clip((t - (until - .06)) / .04, 0, 1)
def cut_off(x: np.ndarray, sr: int = SR) -> bool:
    """is the voice still sounding at full strength in the very last moment?"""
    n = int(.03 * sr); L = np.array([np.sqrt(np.mean(z ** 2)) for z in np.asarray(x, float)[: len(x) // n * n].reshape(-1, n)])
    if len(L) < 40: return False
    c = pitch(x, sr); voice = L[L > .1 * np.percentile(L, 95)]; return bool(np.isfinite(c[-8:]).sum() >= 5 and L[-2:].min() > .5 * np.median(voice))
def look(x: np.ndarray, sr: int = SR) -> Dict[str, Any]: r = started_again(x, sr); return dict(again=list(r) if r else None, cut=cut_off(x, sr))
