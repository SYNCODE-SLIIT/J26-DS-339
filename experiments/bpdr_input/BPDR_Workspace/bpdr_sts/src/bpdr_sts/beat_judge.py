"""Beat Judge: which beat and bar does this hum follow, and how sure are we?

It lists possible beats (speed, first beat, place in the bar), lets a small network score each one, and turns the scores into chances that sum to 1.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

BPM = np.exp(np.arange(np.log(55), np.log(185), .012)); PLACES = 48; TOP = 24; NOTE_IN, CAND_IN = 19, 4


def tune_up(on: np.ndarray, w: np.ndarray, bpm: float, first: float) -> Tuple[float, float]:
    """Small changes of speed and first beat so that the notes sit closer to half beats. A wrong speed of 1% is a third of a beat after 20 seconds."""
    b, a = 60 / bpm, first
    for grid in (.5, .5, .25, .25):
        x = (on - a) / b; k = np.round(x / grid) * grid; u = w * np.exp(-((x - k) / (.3 * grid)) ** 2) + 1e-9; u = u / u.sum(); mk, mo = (u * k).sum(), (u * on).sum(); v = (u * (k - mk) ** 2).sum()
        if v < 1e-6: break
        n = (u * (k - mk) * (on - mo)).sum() / v
        if not .94 < n * bpm / 60 < 1.06: break
        b = n; a = mo - b * mk
    return 60 / b, a


def options(on: np.ndarray, dur: np.ndarray) -> np.ndarray:
    """rows of (bpm, time of a beat, fit): the best-fitting beats, clearly different from each other"""
    w = np.minimum(dur, 1.0) * (dur >= .05) + 1e-6; w = w / w.sum(); p = 60 / BPM; z = np.stack([(w * np.exp(-2j * np.pi * k * on[None] / p[:, None])).sum(1) for k in (1, 2, 4)], 1); ph = np.arange(PLACES) / PLACES
    c = sum(a * np.real(z[:, i:i + 1] * np.exp(2j * np.pi * k * ph[None])) for i, (a, k) in enumerate(((.5, 1), (.3, 2), (.2, 4)))); s = c - .1 * np.log2(BPM / 100)[:, None] ** 2; out: List[Tuple[float, float, float]] = []; s = s.copy()
    for _ in range(TOP):
        i, j = np.unravel_index(int(s.argmax()), s.shape); out.append((*tune_up(on, w, float(BPM[i]), float(ph[j] * p[i])), float(c[i, j]))); d = np.abs(ph - ph[j]); s[np.ix_(np.abs(np.log(BPM / BPM[i])) < .04, np.minimum(d, 1 - d) < .13)] = -9
    return np.array(out)


def views(notes: Sequence[Dict[str, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every option (TOP x 4 places in the bar): what each note looks like. Returns options x notes x NOTE_IN, options x CAND_IN, options x (bpm, time of beat 1)"""
    on = np.array([n["on"] for n in notes]); off = np.array([n["off"] for n in notes]); m = np.array([n["cents"] for n in notes]) / 100; db = np.array([n["db"] for n in notes]); dur = off - on; O = options(on, dur); n = len(on); step = np.r_[0, np.diff(m)]; nxt = np.r_[np.diff(m), 0]; F, G, A = [], [], []
    for bpm, first, fit in O:
        b = 60 / bpm; pos = (on - first) / b; k = np.floor(pos[0] + .25); io = np.r_[np.diff(on), dur[-1]] / b; same = np.stack([np.log(np.maximum(io, .05)), np.log(np.maximum(dur / b, .05)), np.clip(step / 6, -2, 2), np.clip(nxt / 6, -2, 2), np.clip((m - np.median(m)) / 6, -2, 2), np.clip((db - np.median(db)) / 10, -2, 2), np.arange(n) == 0, np.arange(n) == n - 1, 4 * (pos * 4 - np.round(pos * 4)) / 4], 1)
        for q in range(4):
            x = pos - k + q; ang = 2 * np.pi * x[:, None] / np.array([4., 2., 1., .5]); F.append(np.concatenate([np.sin(ang), np.cos(ang), same, np.stack([np.abs(((x + 2) % 4) - 2) < .2, np.abs(((x + 1) % 2) - 1) < .2], 1)], 1)); G.append([np.log(bpm / 100), fit, O[0, 2] - fit, x[0] / 4]); A.append((bpm, first + (k - q) * b))
    return np.array(F, np.float32), np.array(G, np.float32), np.array(A)


class BeatJudge(nn.Module):
    def __init__(self, d: int = 48) -> None:
        super().__init__(); self.inp = nn.Sequential(nn.Linear(NOTE_IN, d), nn.GELU(), nn.Dropout(.1)); self.gru = nn.GRU(d, d, batch_first=True, bidirectional=True); self.out = nn.Sequential(nn.Linear(4 * d + CAND_IN, d), nn.GELU(), nn.Dropout(.2), nn.Linear(d, 1))

    def forward(self, x: torch.Tensor, g: torch.Tensor, there: torch.Tensor) -> torch.Tensor:
        """x: tunes x options x notes x NOTE_IN; there: tunes x notes (1 = a note). Returns tunes x options scores."""
        t, o, n, f = x.shape; h = self.gru(self.inp(x.reshape(t * o, n, f)))[0]; k = there[:, None].expand(t, o, n).reshape(t * o, n, 1); mean = (h * k).sum(1) / k.sum(1); top = h.masked_fill(k == 0, -9).max(1).values; return self.out(torch.cat([mean, top, g.reshape(t * o, -1)], 1)).reshape(t, o)


def agree(at: np.ndarray, true_beat: np.ndarray, bpm: float, first: float, bar: int = 4) -> float:
    """share of notes whose place in the bar is right (less than a third of a beat off)"""
    d = (at - first) * bpm / 60 - true_beat; return float(np.mean(np.abs((d + bar / 2) % bar - bar / 2) < .33))


def together(p: np.ndarray, A: np.ndarray, on: np.ndarray) -> Tuple[int, float, np.ndarray]:
    """Options that put the notes on the same places in the bar are one answer, so their chances are added. Returns the best option, its chance, and all sums."""
    x = (on[None] - A[:, 1:2]) * A[:, :1] / 60; d = np.abs((x[:, None] - x[None] + 2) % 4 - 2); same = (d < .33).mean(2) >= .7; s = same @ p; i = int(np.argmax(s + 1e-3 * p)); return i, float(min(1.0, s[i])), s
