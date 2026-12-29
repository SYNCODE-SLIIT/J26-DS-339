"""Is this speech, humming or singing with words? Decided from the sound, so that the user is never asked.

Each few seconds are judged alone, so one recording may hold more than one kind. A small logistic model (tools/train_voice_kind.py); no claim of novelty.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

KINDS = ("speech", "humming", "singing")
WEIGHTS = Path(__file__).with_name("voice_kind.json")
WINDOW_S, STEP_S = 4.0, 1.0
_W: Optional[Dict[str, Any]] = None


def bands(x: np.ndarray, sr: int, t: np.ndarray) -> np.ndarray:
    """frames x 10 log energies between 100 and 4000 Hz, at the times t."""
    n = int(.04 * sr); w = np.hanning(n); f = np.fft.rfftfreq(n, 1 / sr); edge = np.geomspace(100, 4000, 11); i = np.clip((np.asarray(t) * sr).astype(int) - n // 2, 0, max(0, len(x) - n))
    y = np.pad(x, (0, max(0, n - len(x)))); p = np.abs(np.fft.rfft(y[i[:, None] + np.arange(n)] * w, axis=1)) ** 2
    return np.log(np.stack([p[:, (f >= a) & (f < b)].sum(1) if ((f >= a) & (f < b)).any() else p[:, np.abs(f - a).argmin()] for a, b in zip(edge, edge[1:])], 1) + 1e-9)


def measure(t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, B: np.ndarray) -> Optional[np.ndarray]:
    """Ten numbers for one window: how still the pitch is, how long the voiced parts are, and how much the mouth shape changes. None when there is too little voice."""
    v = np.asarray(voiced, bool) & np.isfinite(f0) & (np.asarray(f0) > 0)
    if v.sum() < 25:
        return None
    dt = float(np.median(np.diff(t))); c = 1200 * np.log2(np.where(v, f0, 440.0) / 440.0); w = max(2, int(round(.1 / dt))); ok = v[w:] & v[:-w]
    if ok.sum() < 10:
        return None
    d = np.abs(c[w:] - c[:-w])[ok]; e = np.flatnonzero(np.diff(np.r_[0, v, 0])); run = (e[1::2] - e[::2]) * dt; loud = B.max(1) > np.percentile(B.max(1), 95) - 6.5; shape = B - B.mean(1, keepdims=True); move = np.abs(shape[w:] - shape[:-w]).mean(1)[ok]
    return np.array([np.mean(d < 30), np.mean(d < 60), np.log(np.median(d) + 1), v[loud].mean() if loud.any() else 0, np.log(np.median(run)), np.log(run.max()), np.log(np.ptp(np.percentile(c[v], [5, 95])) + 1), shape[v].std(0).mean(), np.median(move), np.percentile(move, 90)])


def windows(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray) -> Tuple[List[float], np.ndarray]:
    B = bands(np.asarray(x, float), sr, t); end = float(t[-1]); at = np.arange(0, max(.01, end - WINDOW_S + .01), STEP_S); T, M = [], []
    for a in at:
        k = (t >= a) & (t < a + WINDOW_S); m = measure(t[k], np.asarray(f0)[k], np.asarray(voiced)[k], B[k]) if k.sum() > 20 else None
        if m is not None:
            T.append(float(a + min(WINDOW_S, end) / 2)); M.append(m)
    return T, np.array(M)


def odds(M: np.ndarray, W: Dict[str, Any]) -> np.ndarray:
    z = np.c_[(M - np.array(W["mean"])) / np.array(W["std"]), np.ones(len(M))] @ np.array(W["w"]); z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)


def tell(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray) -> Dict[str, Any]:
    """kind, how sure (0 to 1), and the same over time. kind is None when there is too little voice."""
    global _W
    _W = _W or json.loads(WEIGHTS.read_text(encoding="utf-8")); T, M = windows(x, sr, t, f0, voiced)
    if not len(T):
        return dict(kind=None, sure=0.0, chance={}, over_time=[])
    P = odds(M, _W); p = P.mean(0); k = int(p.argmax())
    return dict(kind=KINDS[k], sure=round(float(p[k]), 3), chance={n: round(float(q), 3) for n, q in zip(KINDS, p)}, over_time=[dict(at_s=round(a, 2), **{n: round(float(q), 3) for n, q in zip(KINDS, r)}) for a, r in zip(T, P)])
