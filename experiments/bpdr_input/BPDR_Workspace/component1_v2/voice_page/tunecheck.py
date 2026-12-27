"""Where in a recording is no clear tune heard? No song or score is needed.

Every half second the last two seconds of the pitch line are judged by five plain numbers: how much is voiced, how much of that rests on a steady note, how long the
longest steady note is, how fast the pitch slides, and how many different steady notes there are. A small logistic model turns them into the chance of "no clear tune".
The numbers are known from the literature on speech and song (Sarasola et al. 2019; Tierney et al. 2018); they are not new.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
WINDOW, STEP, FRAME = 2., .5, .01
SHORTEST, JOIN, VOICE = 1.5, .7, .8         # an unclear part lasts at least 1.5 s, with .8 s of voice; parts closer than .7 s are one part


def steady(c: np.ndarray, wide: float = 100., frames: int = 15) -> np.ndarray:
    """True where the pitch (cents, nan = no voice) stays within `wide` cents for at least `frames` frames"""
    out = np.zeros(len(c), bool)
    if len(c) < frames: return out
    w = np.lib.stride_tricks.sliding_window_view(c, frames); ok = w.max(1) - w.min(1) <= wide      # nan makes this False
    for i in np.flatnonzero(ok): out[i:i + frames] = True
    return out

def runs(m: np.ndarray) -> List[Tuple[int, int]]: e = np.flatnonzero(np.diff(np.r_[0, np.asarray(m, int), 0])); return list(zip(e[::2], e[1::2]))

def cents(f0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    f = np.nan_to_num(np.asarray(f0, float)); v = np.asarray(voiced, bool) & (f > 0); return np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440), np.nan)

def numbers(c: np.ndarray) -> Optional[np.ndarray]:
    """five numbers for one window of the pitch line; None when there is hardly any voice"""
    v = np.isfinite(c)
    if v.sum() < 25: return None
    s = steady(c); d = np.abs(c[5:] - c[:-5]); d = d[np.isfinite(d)]; r = [b - a for a, b in runs(s)]; q = np.round(c[s] / 100) if s.any() else np.array([]); levels = sum((q == u).sum() >= 10 for u in np.unique(q))
    return np.array([v.mean(), s.sum() / v.sum(), np.log1p(max(r, default=0)), np.log1p(np.median(d)) if len(d) else 5., min(levels, 5)])

def windows(c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """centre times and numbers of all windows with enough voice"""
    n, h = int(WINDOW / FRAME), int(STEP / FRAME); T, X = [], []
    for a in range(0, max(1, len(c) - n + h), h):
        a = min(a, max(0, len(c) - n)); q = numbers(c[a:a + n])
        if q is not None: T.append((a + min(n, len(c)) / 2) * FRAME); X.append(q)
    return np.array(T), np.array(X).reshape(-1, 5)

def chance(X: np.ndarray, W: Dict[str, Any]) -> np.ndarray: return 1 / (1 + np.exp(-(((X - np.array(W["mean"])) / np.array(W["std"])) @ np.array(W["w"]) + W["b"])))

def parts(T: np.ndarray, P: np.ndarray, c: np.ndarray, cut: float) -> List[Tuple[float, float]]:
    """start and end of every part with no clear tune, in seconds, moved to the nearest breath"""
    n = len(c); s = np.zeros(n); k = np.zeros(n)
    for t, p in zip(T, P): a, b = int(max(0, (t - WINDOW / 2) / FRAME)), int(min(n, (t + WINDOW / 2) / FRAME)); w = np.interp(np.arange(a, b) * FRAME, [t - WINDOW / 2, t, t + WINDOW / 2], [.05, 1, .05]); s[a:b] += w * p; k[a:b] += w
    bad = np.where(k > 0, s / np.maximum(k, 1e-9), 0) > cut; R: List[List[int]] = []
    for a, b in runs(bad):
        if R and (a - R[-1][1]) * FRAME < JOIN: R[-1][1] = b
        else: R.append([a, b])
    quiet = [(a + b) // 2 for a, b in runs(~np.isfinite(c)) if b - a >= 8] + [0, n]; near = lambda i: min((q for q in quiet if abs(q - i) <= 50), key=lambda q: abs(q - i), default=i)
    out = []
    for a, b in R:
        a, b = near(a), near(b)
        if (b - a) * FRAME >= SHORTEST and np.isfinite(c[a:b]).sum() * FRAME >= VOICE: out.append((a * FRAME, b * FRAME))
    return out

def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Dict[str, Any]:
    """logistic model, both kinds count the same"""
    m, s = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - m) / s, np.ones(len(X))]; w = w / np.where(y, w[y].sum(), w[~y].sum()) / 2; b = np.zeros(Z.shape[1]); reg = np.r_[np.ones(X.shape[1]), 0] * .002
    for _ in range(60):
        p = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ ((p - y) * w) + reg * b; H = (Z * (w * p * (1 - p))[:, None]).T @ Z + np.diag(reg + 1e-9); b -= np.linalg.solve(H, g)
    return dict(mean=m.tolist(), std=s.tolist(), w=b[:-1].tolist(), b=float(b[-1]))

def load() -> Dict[str, Any]: return json.loads(Path(__file__).with_name("tunecheck.json").read_text(encoding="utf-8"))
def unclear(t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, W: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """parts with no clear tune, their share of the voice, and the chance over time"""
    W = W or load(); g = np.arange(0, float(t[-1]) + .02, FRAME); i = np.clip(np.searchsorted(t, g - FRAME / 2), 0, len(t) - 1); c = cents(np.asarray(f0)[i], np.asarray(voiced)[i]); T, X = windows(c)
    if not len(T): return dict(parts=[], share=0., at=[], chance=[])
    P = chance(X, W); Q = parts(T, P, c, W["cut"]); v = np.isfinite(c); return dict(parts=Q, share=float(sum(v[int(a / FRAME):int(b / FRAME)].sum() for a, b in Q) / max(1, v.sum())), at=T.tolist(), chance=P.tolist())
