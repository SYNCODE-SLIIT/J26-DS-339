"""Step 2 of version 2: a note the next part's reader still hears differently from us is held steady, and the reader is asked whether that helped.
The voice is taken apart and put together by WORLD (pyworld, a tool by others). Used only inside the steadied notes; elsewhere the person's own samples stay."""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from . import handover as H

STEP = .005                 # seconds between two points of the pitch line
SAME = .05                  # a start this close is right; a shorter silence is no gap
BORDER = .05                # a pitch this close to the border between two semitones is not sure enough to be moved
WAIT = .13                  # most time at the start of a note that may be muted, when the reader starts it early
LONG, DEEP = .11, 2.        # dip before a repeated note of the same pitch: seconds, semitones
QUIET, EDGE, ROUNDS = 40., .012, 4

class Voice:
    def __init__(self, x: np.ndarray, sr: int) -> None:
        import pyworld as pw
        from .engine.decomposition import extract_f0_independent
        self.x, self.sr = np.ascontiguousarray(np.asarray(x, np.float64)), sr; t, f, v = extract_f0_independent(np.asarray(x, np.float32), sr)[:3]; v = np.asarray(v, bool) & np.isfinite(f) & (np.nan_to_num(f) > 0)
        self.t = np.arange(int(len(x) / sr / STEP) + 1) * STEP; near = np.interp(self.t, t, v.astype(float)) > .5; f0 = np.where(near, np.interp(self.t, t[v], f[v]), 0.); self.sp, self.ap = pw.cheaptrick(self.x, f0, self.t, sr), pw.d4c(self.x, f0, self.t, sr); self.line = np.where(near, 12 * np.log2(np.maximum(f0, 1) / 440) + 69, np.nan)
    def make(self, line: np.ndarray) -> np.ndarray:
        import pyworld as pw
        y = pw.synthesize(np.where(np.isfinite(line), 440 * 2 ** ((np.nan_to_num(line) - 69) / 12), 0.), self.sp, self.ap, self.sr, STEP * 1000); return np.pad(y, (0, max(0, len(self.x) - len(y))))[: len(self.x)]

def for_people(V: Voice, x: np.ndarray, T: np.ndarray, S: np.ndarray) -> np.ndarray:
    """The same steadied notes without any cut or dip: what the person hears. Never handed on"""
    line, m, ts = V.line.copy(), np.zeros(len(x)), np.arange(len(x)) / H.SR; fade = .03
    for i in np.flatnonzero(S):
        a, d, q = T[i]; b = a + d; inside = (V.t >= a) & (V.t < b) & np.isfinite(line); go = np.clip(np.minimum((V.t - a) / .06, (b - V.t) / .06), 0, 1); line[inside] = (line + go * (np.round(q) - line))[inside]; m = np.maximum(m, np.clip(np.minimum((ts - a + fade) / fade, (b - ts + fade) / fade), 0, 1))
    y = x * (1 - m) + V.make(line) * m; return y * min(1., .98 / max(float(np.abs(y).max()), 1e-9))

def heard(read: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Is every inside note read at the right time, at its pitch and in one piece?"""
    whole = np.array([((read[:, 0] > s + .06) & (read[:, 0] < s + d - .05)).sum() == 0 if len(read) else False for s, d, _ in N], bool)
    return (np.abs(H.errors(read, N)) <= SAME) & whole

def _mute(n: int, parts: list) -> np.ndarray:
    t = np.arange(int(n / H.SR / .002) + 2) * .002; g = np.zeros(len(t))
    for a, b in parts:
        if b > a: g = np.minimum(g, -QUIET * np.clip(np.minimum((t - a + .008) / .016, (b - t + .008) / .016), 0, 1))
    return 10 ** (np.interp(np.arange(n) / H.SR, t, g) / 20)

def repair(x: np.ndarray, T: np.ndarray, reader: H.Reader, y1: np.ndarray, k1: np.ndarray, r1: np.ndarray, border: float = BORDER) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Voice], np.ndarray]:
    """x: the voice, T: inside notes, y1/k1/r1: sound, knobs and reading after the loudness step. Returns sound, knobs, steadied notes, reading, the voice taken apart, muted time at the start of each note"""
    N = T.copy(); N[:, 2] = np.round(N[:, 2]); n = len(N); on, end = N[:, 0], N[:, 0] + N[:, 1]; ok1 = heard(r1, N); S = ~ok1 & (.5 - np.abs(T[:, 2] - N[:, 2]) >= border); same = (y1, k1, np.zeros(n, bool), r1, None, np.zeros(n))
    if not S.any(): return same
    V = Voice(x, H.SR); t, sung = V.t, np.isfinite(V.line); gap = np.r_[True, on[1:] - end[:-1] > SAME]; ts = np.arange(len(x)) / H.SR
    def sound(S: np.ndarray, w: np.ndarray, k: np.ndarray) -> np.ndarray:
        y, mutes, used = V.line.copy(), [], []
        for i in np.flatnonzero(S):
            a = on[i] + min(w[i], .5 * N[i, 1]); y[(t >= a) & (t < end[i]) & sung] = N[i, 2]; used.append((on[i], end[i]))
            if gap[i] and w[i] > 0: mutes.append((on[i] - .15, a))
            if i and not gap[i] and N[i - 1, 2] == N[i, 2]: b = max(on[i - 1] + .4 * N[i - 1, 1], on[i] - LONG); y[(t >= b) & (t < on[i]) & sung] = N[i, 2] - DEEP; used.append((b, on[i]))
        m = np.zeros(len(x))
        for a, b in used: m = np.maximum(m, np.clip(np.minimum((ts - a + EDGE) / EDGE, (b - ts + EDGE) / EDGE), 0, 1))
        return (x * (1 - m) + V.make(y) * m) * H.gain(np.where(S, k, k1), on, len(x)) * _mute(len(x), mutes)
    w, k = np.zeros(n), np.zeros(n); bw, bk, best = w.copy(), k.copy(), np.full(n, 9.)
    for _ in range(ROUNDS):
        e = H.errors(reader(sound(S, w, k)), N); up = np.abs(e) < best; best = np.where(up, np.abs(e), best); bw, bk = np.where(up, w, bw), np.where(up, k, bk); far = (np.abs(e) > .015) & (np.abs(e) < 1)
        w = np.where(far, np.clip(w - .8 * e, 0, WAIT), w); k = np.where(far & (((e > 0) & (w == 0)) | ((e < 0) & (w >= WAIT))), np.clip(k - .7 * e / .06, -1, 1), k)
    for _ in range(2):                                                                    # take back what did not work, or spoiled a neighbour
        y = sound(S, bw, bk); r = reader(y); now = heard(r, N); lost = ok1 & ~now; drop = S & (~now | lost | np.r_[lost[1:], False] | np.r_[False, lost[:-1]])
        if not drop.any(): break
        S = S & ~drop
        if not S.any(): return same
    else: y = sound(S, bw, bk); r = reader(y); now = heard(r, N)
    return (y * min(1., .98 / max(float(np.abs(y).max()), 1e-9)), np.where(S, bk, k1), S, r, V, bw) if now.sum() > ok1.sum() else same
