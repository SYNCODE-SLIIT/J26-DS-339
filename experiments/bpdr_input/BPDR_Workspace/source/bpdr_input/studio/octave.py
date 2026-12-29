"""Undo short one-octave slips of the pitch tracker (D3 D4 D3 while the singer holds D3).

Each voiced frame may move by one octave. Moving costs a little per frame and every jump larger than a fifth costs a lot, so a slip shorter
than about ``MAX_SLIP_S`` is folded back, while a longer octave leap that the singer really made is kept.
"""
import numpy as np

MAX_SLIP_S = 0.5
MIN_JUMPS_PER_S = 1.5      # on good singers the fix does slightly more harm than good, so it only runs when the line keeps jumping


def octave_jumps_per_s(trk):
    """Sudden jumps of about one octave between neighbouring voiced frames, per second of voice."""
    t, f0 = np.asarray(trk["t"], float), np.asarray(trk["f0"], float); v = np.asarray(trk["voiced"], bool) & np.isfinite(f0) & (f0 > 0)
    if v.sum() < 25:
        return 0.0
    m = np.where(v, 12 * np.log2(np.where(v, f0, 1.0)), np.nan); d = np.abs(np.diff(m))
    return float(((d > 10.5) & (d < 13.5)).sum() / (v.sum() * np.median(np.diff(t))))


def fix_octave_slips(trk, max_slip_s=None):
    """Return (track, seconds changed). Only f0 changes, only by exactly one octave."""
    limit = MAX_SLIP_S if max_slip_s is None else max_slip_s
    t, f0 = np.asarray(trk["t"], float), np.asarray(trk["f0"], float)
    i = np.flatnonzero(np.asarray(trk["voiced"], bool) & np.isfinite(f0) & (f0 > 0))
    if len(i) < 3 or limit <= 0 or (max_slip_s is None and octave_jumps_per_s(trk) < MIN_JUMPS_PER_S):
        return trk, 0.0
    hop = float(np.median(np.diff(t))); m = 12 * np.log2(f0[i]); off = np.array([0.0, -12.0, 12.0])
    stay = np.array([0.0, 1.0, 1.0]) * hop; best = stay.copy(); back = np.zeros((len(i), 3), int)
    for k in range(1, len(i)):
        leap = np.abs((m[k] + off)[None, :] - (m[k - 1] + off)[:, None])             # from (row) to (column)
        cost = best[:, None] + np.where(leap > 8.5, limit / 2, 0.0)
        back[k] = cost.argmin(0); best = cost.min(0) + stay
    s = np.zeros(len(i), int); s[-1] = int(best.argmin())
    for k in range(len(i) - 1, 0, -1):
        s[k - 1] = back[k, s[k]]
    if not s.any():
        return trk, 0.0
    new = f0.copy(); new[i] = f0[i] * 2 ** (off[s] / 12)
    return dict(trk, f0=new), round(float((s != 0).sum() * hop), 3)
