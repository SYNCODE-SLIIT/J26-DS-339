"""Hum Reader, part 1: where does each hummed note start and end? A small convolution + GRU network, light enough for a normal laptop.

sound -> 48 loudness bands and pitch movement every 10 ms -> chance of a note start and of "a note is sounding" every 20 ms -> notes.
"""
from typing import Any, Dict, List

import numpy as np
import torch
from torch import nn

SR, HOP, BANDS, STEP_S = 16000, 160, 48, .02
_FB = None


def _bank() -> np.ndarray:
    global _FB
    if _FB is None:
        f = np.fft.rfftfreq(1024, 1 / SR); mel = lambda x: 2595 * np.log10(1 + x / 700); e = np.interp(np.linspace(mel(70), mel(7600), BANDS + 2), mel(np.arange(0, 8001.)), np.arange(0, 8001.))
        _FB = np.stack([np.maximum(0, np.minimum((f - a) / (b - a), (c - f) / (c - b))) for a, b, c in zip(e, e[1:], e[2:])], 1)
    return _FB


def features(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """frames (10 ms) x (BANDS + 5). Loudness is relative to the recording, pitch only as movement."""
    from math import gcd
    from scipy.signal import resample_poly
    x = np.asarray(x, np.float32)
    if sr != SR: g = gcd(int(sr), SR); x = resample_poly(x, SR // g, int(sr) // g)
    n = len(x) // HOP + 1; y = np.pad(x, (512, 1024)); W = np.hanning(640); W = np.pad(W, 192); S = np.empty((n, BANDS), np.float32)
    for i in range(0, n, 512):
        k = np.arange(i, min(n, i + 512)); S[k] = np.log((np.abs(np.fft.rfft(y[k[:, None] * HOP + np.arange(1024)] * W, axis=1)) ** 2) @ _bank() + 1e-8)
    S = np.clip((S - np.percentile(S, 98)) / 4, -4, 1); g = np.arange(n) * .01; i = np.clip(np.searchsorted(t, g - .005), 0, len(t) - 1); v = (np.asarray(voiced, bool) & np.isfinite(f0) & (np.nan_to_num(f0) > 0))[i]
    c = np.interp(np.arange(n), np.flatnonzero(v), 1200 * np.log2(np.asarray(f0)[i][v] / 440)) if v.any() else np.zeros(n); d = lambda k: np.r_[np.zeros(k), c[k:] - c[:-k]] / 100
    return np.concatenate([S, np.stack([v, np.clip(d(1), -2, 2), np.clip(d(5), -4, 4), np.clip(d(10), -6, 6), np.exp(-np.abs(d(5)) * 3)], 1)], 1).astype(np.float32)


class HumReader(nn.Module):
    def __init__(self, d: int = 96, hidden: int = 96) -> None:
        super().__init__(); n = BANDS + 5
        self.front = nn.Sequential(nn.Conv1d(n, d, 5, padding=2), nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(.1), nn.Conv1d(d, d, 5, padding=2), nn.BatchNorm1d(d), nn.GELU(), nn.Conv1d(d, d, 4, stride=2, padding=1), nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(.2))
        self.gru = nn.GRU(d, hidden, batch_first=True, bidirectional=True); self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """batch x frames x numbers -> batch x frames/2 x (start, sounding), before the sigmoid."""
        return self.out(self.gru(self.front(x.transpose(1, 2)).transpose(1, 2))[0])


def to_notes(start: np.ndarray, on: np.ndarray, cut: float = .4) -> List[List[float]]:
    """start and end times from the two chances. A start is a local peak above cut; two starts are at least 80 ms apart."""
    s = np.r_[0, start, 0]; i = np.flatnonzero((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:]) & (start >= cut)); keep: List[int] = []
    for k in i[np.argsort(-start[i])]:
        if all(abs(k - j) >= 4 for j in keep): keep.append(int(k))
    keep = sorted(keep); out = []
    for a, b in zip(keep, keep[1:] + [len(start)]):
        l, m, r = s[a], s[a + 1], s[a + 2]; w = l - 2 * m + r; fine = .5 * (l - r) / w if w < 0 else 0.0; quiet = np.flatnonzero(on[a + 2:b] < .5); e = a + 2 + quiet[0] if len(quiet) else b
        out.append([(a + float(np.clip(fine, -.5, .5))) * STEP_S, max(e, a + 3) * STEP_S])
    return out


def with_pitch(notes: List[List[float]], t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, energy_db: np.ndarray) -> List[Dict[str, Any]]:
    """Adds the hummed pitch (cents above A440), taken from the steady middle of each note. Notes without any pitch are dropped."""
    from . import octave as _octave
    from .note_repair import note_centres
    v = np.asarray(voiced, bool) & np.isfinite(f0) & (np.nan_to_num(f0) > 0)
    if v.sum() < 10: return []
    f = np.asarray(_octave.fix_octave_slips(dict(t=t, f0=f0, voiced=v))[0]["f0"], float); c = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan); seg, keep = [], []
    for a, b in notes:
        i, j = np.searchsorted(t, [a, b])
        if np.isfinite(c[i:j]).sum() >= 3: seg.append((i, j)); keep.append((a, b))
    return [dict(on=a, off=b, cents=float(m), db=float(np.max(energy_db[i:j]))) for (a, b), (i, j), m in zip(keep, seg, note_centres(c, seg)) if np.isfinite(m)] if seg else []
