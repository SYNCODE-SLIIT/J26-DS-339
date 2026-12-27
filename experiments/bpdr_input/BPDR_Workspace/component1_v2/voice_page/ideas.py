"""Suggested tunes. A small network that fills in the pitches of missing notes when the rhythm and the notes around them are known; with no notes known it writes a whole tune.
Trained on POP909 (MIT) and Nottingham (GPL-3). It does not know what the person had in mind: these are ideas."""
from __future__ import annotations
from pathlib import Path
from typing import Any, List, Optional, Sequence
import numpy as np
LOW, SIZE, MASK, START = -14, 40, 40, 41; FILE = Path(__file__).with_name("ideas.npz"); _NET: Any = None
def features(on: np.ndarray, dur: np.ndarray, beat: Optional[np.ndarray], minor: int) -> np.ndarray:
    """per note: length and gap (against the usual length), place in the bar (0 = not known), how far from the start and the end, mode"""
    n = len(on); u = np.median(np.r_[np.diff(on), dur[-1]]) + 1e-6; step = np.r_[np.diff(on), dur[-1]]; gap = np.maximum(0, step - dur); k = np.arange(n); b = np.zeros((n, 3))
    if beat is not None: b = np.stack([np.ones(n), beat % 16 < 1, beat % 4 < 1], 1)
    return np.c_[np.log(np.maximum(step, 1e-3) / u), np.log(np.maximum(dur, 1e-3) / u), gap > .6 * u, b, np.exp(-k / 3), np.exp(-(n - 1 - k) / 3), k / max(1, n - 1), np.full(n, minor)].astype(np.float32)
def net() -> Any:
    import torch
    from torch import nn
    class N(nn.Module):
        def __init__(s) -> None: super().__init__(); s.e = nn.Embedding(42, 32); s.f = nn.Linear(10, 32); s.c = nn.GRU(64, 96, batch_first=True, bidirectional=True, num_layers=2, dropout=.2); s.d = nn.GRU(192 + 32, 160, batch_first=True); s.o = nn.Sequential(nn.Dropout(.2), nn.Linear(160, SIZE))
        def around(s, X: Any, K: Any) -> Any: return s.c(torch.cat([s.e(K), s.f(X)], -1))[0]
        def forward(s, X: Any, K: Any, P: Any) -> Any: C = s.around(X, K); return s.o(s.d(torch.cat([C, s.e(torch.cat([torch.full_like(P[:, :1], START), P[:, :-1]], 1))], -1))[0])
    return N()
def load() -> Any:
    import torch
    global _NET
    if _NET is None: z = np.load(FILE); m = net(); m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}); _NET = m.eval()
    return _NET
def write(on: Sequence[float], dur: Sequence[float], known: Sequence[Optional[int]], minor: int = 0, seed: int = 0, heat: float = .8, top: int = 6, end_home: bool = True) -> List[int]:
    """known: semitones above the home note, None = please suggest. Returns all notes"""
    import torch
    m = load(); r = np.random.default_rng(seed); n = len(on); X = torch.from_numpy(features(np.asarray(on, float), np.asarray(dur, float), None, minor))[None]; K = torch.tensor([[MASK if k is None else int(np.clip(k - LOW, 0, SIZE - 1)) for k in known]]); out: List[int] = []; h = None; p = START
    with torch.no_grad():
        C = m.around(X, K)
        for i in range(n):
            y, h = m.d(torch.cat([C[:, i:i + 1], m.e(torch.tensor([[p]]))], -1), h); l = m.o(y)[0, 0].numpy() / heat
            if known[i] is not None: p = int(K[0, i])
            else:
                if len(out) >= 2 and out[-1] == out[-2]: l[out[-1] - LOW] -= 1.2                     # not the same note for ever
                if end_home and i == n - 1: l[[q for q in range(SIZE) if (q + LOW) % 12 not in (0,) or (out and abs(q + LOW - out[-1]) > 7)]] -= 9; l = np.where(l < l.max() - 5, -1e9, l)      # ends on the home note, without a big jump
                l[np.argsort(l)[:-top]] = -1e9; q = np.exp(l - l.max()); p = int(r.choice(SIZE, p=q / q.sum()))
            out.append(p + LOW)
    return out
def three(on: Sequence[float], dur: Sequence[float], known: Sequence[Optional[int]], minor: int = 0, seed: int = 0, n: int = 3) -> List[List[int]]:
    """versions that differ from each other in at least a third of the suggested notes"""
    miss = [i for i, k in enumerate(known) if k is None]; L: List[List[int]] = []
    for s in range(60):
        t = write(on, dur, known, minor, 1000 * seed + s)
        if len(set(t[i] for i in miss)) >= min(3, len(miss)) and all(np.mean([t[i] != q[i] for i in miss]) >= 1 / 3 for q in L): L.append(t)
        if len(L) == n: break
    return L
