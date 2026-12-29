"""Key Judge: which of the 24 keys does this hum follow, and how sure are we? Same idea as the Beat Judge: score every option, turn the scores into chances."""
from typing import Dict, Sequence

import numpy as np
import torch
from torch import nn

KEYS = [(k, m) for m in ("major", "minor") for k in range(12)]; NOTE_IN = 23


def views(notes: Sequence[Dict[str, float]]) -> np.ndarray:
    """24 keys x notes x NOTE_IN. A note between two semitones counts partly for both."""
    m = np.array([n["cents"] for n in notes]) / 100 + 69; on = np.array([n["on"] for n in notes]); dur = np.array([n["off"] for n in notes]) - on; db = np.array([n["db"] for n in notes]); n = len(m)
    z = (np.minimum(dur, 1) * np.exp(2j * np.pi * m)).sum(); m = m - np.angle(z) / (2 * np.pi); lo = np.floor(m); up = m - lo; up = np.clip((up - .5) * 1.6 + .5, 0, 1); P = np.zeros((n, 12)); i = np.arange(n); P[i, lo.astype(int) % 12] += 1 - up; P[i, (lo.astype(int) + 1) % 12] += up
    gap = np.r_[on[1:] - on[:-1] - dur[:-1], 1.0]; same = np.stack([np.log(np.maximum(dur, .05)), np.clip(gap, 0, 1), i == 0, i == n - 1, np.clip(np.r_[0, np.diff(m)] / 6, -2, 2), np.clip(np.r_[np.diff(m), 0] / 6, -2, 2), np.clip((db - np.median(db)) / 10, -2, 2), np.clip((m - np.median(m)) / 6, -2, 2), 1 - 2 * np.abs(up - .5), np.full(n, np.log(n / 20))], 1)
    return np.stack([np.concatenate([np.roll(P, -k, 1), same, np.full((n, 1), q == "minor")], 1) for k, q in KEYS]).astype(np.float32)


class KeyJudge(nn.Module):
    def __init__(self, d: int = 48) -> None:
        super().__init__(); self.inp = nn.Sequential(nn.Linear(NOTE_IN, d), nn.GELU(), nn.Dropout(.1)); self.gru = nn.GRU(d, d, batch_first=True, bidirectional=True); self.out = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Dropout(.2), nn.Linear(d, 1))

    def forward(self, x: torch.Tensor, there: torch.Tensor) -> torch.Tensor:
        t, o, n, f = x.shape; h = self.gru(self.inp(x.reshape(t * o, n, f)))[0]; k = there[:, None].expand(t, o, n).reshape(t * o, n, 1); return self.out(torch.cat([(h * k).sum(1) / k.sum(1), h.masked_fill(k == 0, -9).max(1).values], 1)).reshape(t, o)
