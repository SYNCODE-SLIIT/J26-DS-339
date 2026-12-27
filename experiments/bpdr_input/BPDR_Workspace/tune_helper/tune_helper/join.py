"""Puts a short hum into a recording where no clear tune was heard.

The person hears the last seconds before the unclear part, hums them again and goes on through the unclear part. The repeated bit tells us two things nobody has to
think about: where in the hum the missing part begins, and how much higher or lower the person hums than before. If the repeated bit does not match, nothing is joined.
"""
from __future__ import annotations
from typing import Any, Dict, Tuple
import numpy as np
from .tunecheck import cents, runs
SR = 22050; LEAD = 2.5; GRID = .04; MATCH = .45              # typical distance allowed between the repeated bit and the first take, in semitones
UNSURE = .7                                                  # up to here the page still plays the result, says it is not sure, and the person decides
MOST = 12                                                    # largest shift, in semitones


def pitch(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """pitch line in semitones every 10 ms, nan where there is no voice"""
    import parselmouth
    p = parselmouth.Sound(np.asarray(x, float), sampling_frequency=float(sr)).to_pitch_ac(time_step=.01, pitch_floor=65, pitch_ceiling=900); f = p.selected_array["frequency"]; g = np.arange(int(len(x) / sr * 100)) * .01; i = np.clip(np.searchsorted(p.xs(), g - .005), 0, len(f) - 1); c = cents(f[i], f[i] > 0) / 100
    for a, b in runs(np.isfinite(c)):
        if b - a < 6: c[a:b] = np.nan
    return c

def filled(c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """on the coarse grid: the pitch line with gaps held, and where there is voice"""
    k = int(GRID / .01); n = len(c) // k; q = c[: n * k].reshape(n, k); v = np.isfinite(q).sum(1) >= k / 2; m = np.where(v, np.nanmedian(np.where(np.isfinite(q), q, np.nan), 1) if n else 0, np.nan); i = np.flatnonzero(v)
    return (np.interp(np.arange(n), i, m[i]) if len(i) else np.zeros(n)), v

def follow(a: np.ndarray, va: np.ndarray, b: np.ndarray, vb: np.ndarray, shift: float) -> Tuple[float, int]:
    """the whole of `a` against the beginning of `b` moved by `shift`; `b` may be up to twice as slow or fast. Returns the typical distance and where `a` ends in `b`"""
    n, m = len(a), len(b); d = np.minimum(np.abs(a[:, None] - (b[None] - shift)), 4.); d = np.where(va[:, None] & vb[None], d, np.where(va[:, None] == vb[None], .3, 1.2)); D = np.full((n + 1, m + 1), np.inf); D[0, : min(m, int(1.2 / GRID)) + 1] = np.arange(min(m, int(1.2 / GRID)) + 1) * .02      # up to 1.2 s of waiting first
    for i in range(1, n + 1):
        for s, w in ((1, 1.), (2, 1.05), (0, 1.05)):
            if s: D[i, s:] = np.minimum(D[i, s:], D[i - 1, : m + 1 - s] + w * np.pad(d[i - 1], (0, 0))[s - 1:])
            elif i > 1: D[i, 1:] = np.minimum(D[i, 1:], D[i - 2, : m] + w * (d[i - 1] + d[i - 2]))
    e = D[n] / n; j = int(np.argmin(e)); return float(e[j]), j

def locate(lead: np.ndarray, hum: np.ndarray, sr: int = SR) -> Dict[str, Any]:
    """where the repeated bit ends in the hum (s), how much higher the hum is (semitones), and how well it matched"""
    a, va = filled(pitch(lead, sr)); b, vb = filled(pitch(hum, sr))
    if va.sum() * GRID < .6 or vb.sum() * GRID < .8: return dict(ok=False, why="too short", distance=9., entry=0., shift=0.)
    b, vb = b[: int((3 * LEAD + 1) / GRID)], vb[: int((3 * LEAD + 1) / GRID)]; base = np.median(b[vb]) - np.median(a[va]); best = min(((*follow(a, va, b, vb, base + s), base + s) for s in np.arange(-7, 7.1, .5)), key=lambda q: q[0]); fine = min(((*follow(a, va, b, vb, best[2] + s), best[2] + s) for s in (-.25, 0, .25)), key=lambda q: q[0])
    return dict(ok=bool(fine[0] <= MATCH and abs(fine[2]) <= MOST + .5), why="" if fine[0] <= MATCH else "no match", distance=round(fine[0], 2), entry=fine[1] * GRID, shift=float(fine[2]))

def move(x: np.ndarray, semitones: float, sr: int = SR) -> np.ndarray:
    """same speed, other height (WORLD, a tool by others)"""
    if abs(semitones) < .3: return x
    import pyworld as pw
    y = np.ascontiguousarray(np.asarray(x, np.float64)); f, t = pw.harvest(y, sr, f0_floor=65, f0_ceil=900); z = pw.synthesize(f * 2 ** (semitones / 12), pw.cheaptrick(y, f, t, sr), pw.d4c(y, f, t, sr), sr); return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)]

def loud(x: np.ndarray) -> float: k = np.abs(x) > .1 * max(1e-9, np.abs(x).max()); return float(np.sqrt(np.mean(x[k] ** 2))) if k.any() else 1e-9

def waiting(hum: np.ndarray, sr: int = SR) -> float:
    """seconds before the person really starts (first .1 s of voice that is not very quiet), less a short margin"""
    k = int(.01 * sr); c = pitch(hum, sr); e = np.array([np.sqrt(np.mean(hum[i * k:(i + 1) * k] ** 2)) for i in range(len(c))]); on = np.isfinite(c) & (e > .1 * np.percentile(e, 95)); return max(0., next((a for a, b in runs(on) if b - a >= 10), 0) * .01 - .2)

def join(x: np.ndarray, part: Tuple[float, float], hum: np.ndarray, sr: int = SR, limit: float = MATCH) -> Dict[str, Any]:
    """x with part[0]..part[1] replaced by the matching piece of the hum. The length may change. `sound` is None when the hum does not fit"""
    a, b = (int(q * sr) for q in part); lead = x[max(0, a - int(LEAD * sr)): a]; w = waiting(hum, sr); hum = hum[int(w * sr):]; q = dict(locate(lead, hum, sr), waited=round(w, 2))
    q["sure"] = q["ok"]; q["ok"] = q["why"] != "too short" and q["distance"] <= limit and abs(q["shift"]) <= MOST + .5
    if not q["ok"]: return dict(sound=None, **q)
    c = pitch(hum, sr); v = np.flatnonzero(np.isfinite(c)); v = v[v * .01 >= q["entry"] - .05]
    if len(v) < 30: return dict(sound=None, **{**q, "ok": False, "why": "stopped too early"})
    h = hum[int(q["entry"] * sr): int(min(len(hum), (v[-1] * .01 + .08) * sr))]; h = move(h, -q["shift"], sr); h = h * (loud(x) / loud(h)); n = int(.03 * sr); r = np.linspace(0, 1, n); y = x[:a].copy() if a else np.zeros(0)
    y = np.r_[y[:-n], y[-n:] * (1 - r) + h[:n] * r, h[n:]] if len(y) >= n else h; t = x[b:]
    if len(t) > n: y = np.r_[y[:-n], y[-n:] * (1 - r) + t[:n] * r, t[n:]]
    return dict(sound=y / max(1., np.abs(y).max() / .98), new_part=(a / sr, (a + len(h)) / sr), **q)
