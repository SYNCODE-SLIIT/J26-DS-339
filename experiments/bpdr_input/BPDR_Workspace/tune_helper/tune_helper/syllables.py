"""Finds every spoken vowel (start and end) with a small network trained on LibriSpeech train-clean-5 (20 people, CC BY 4.0) with the LibriSpeech Alignments (CC BY 4.0). About 45 thousand numbers; no words, no language rules."""
from __future__ import annotations
from pathlib import Path
from typing import Any, List
from types import SimpleNamespace
import numpy as np
SR, HOP = 22050, 220; FILE = Path(__file__).with_name("syllables.npz"); _NET: Any = None
def mel(x: np.ndarray) -> np.ndarray:
    """log energies in 48 bands every 10 ms, level taken out"""
    import librosa
    S = librosa.feature.melspectrogram(y=np.asarray(x, np.float32), sr=SR, n_fft=1024, win_length=660, hop_length=HOP, n_mels=48, fmin=60, fmax=8000); L = 10 * np.log10(S + 1e-9).T; L = np.maximum(L, np.percentile(L, 99) - 65); return ((L - np.percentile(L, 95)) / 20 + 1).astype(np.float32)
def net() -> Any:
    import torch
    from torch import nn
    class N(nn.Module):
        def __init__(s) -> None: super().__init__(); s.c = nn.Sequential(nn.Conv1d(48, 48, 5, padding=2), nn.ReLU(), nn.Dropout(.2), nn.Conv1d(48, 48, 5, padding=2), nn.ReLU(), nn.Dropout(.2)); s.g = nn.GRU(48, 40, batch_first=True, bidirectional=True); s.o = nn.Linear(80, 2)
        def forward(s, X: Any) -> Any: return s.o(s.g(s.c(X.transpose(1, 2)).transpose(1, 2))[0])
    return N()
def vowels(P: np.ndarray, cut: float) -> List[List[float]]:
    """P: chance of a vowel start and of being inside a vowel, per 10 ms -> [start, end] in seconds"""
    s, v = P[:, 0], P[:, 1]; T = [i for i in range(1, len(s) - 1) if s[i] >= cut and s[i] >= s[max(0, i - 4): i + 5].max()]; out = []
    for i, a in enumerate(T):
        end = min(len(v), T[i + 1] if i + 1 < len(T) else len(v)); b = a + 3
        while b < end and v[b] > .4: b += 1
        out.append([a * HOP / SR, min(b, end) * HOP / SR])
    return out
def find(x: np.ndarray) -> List[Any]:
    """spans as the older code wants them"""
    import torch
    global _NET
    if _NET is None: z = np.load(FILE); m = net(); m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files if k != "cut"}); _NET = (m.eval(), float(z["cut"]))
    with torch.no_grad(): P = torch.sigmoid(_NET[0](torch.from_numpy(mel(x))[None]))[0].numpy()
    V = vowels(P, _NET[1]); k = int(.01 * SR); e = np.array([np.sqrt(np.mean(np.square(x[i * k:(i + 1) * k])) + 1e-12) for i in range(len(x) // k)]); floor = np.percentile(e, 95) * .03; out = []
    for i, (a, b) in enumerate(V):
        left, right = (V[i - 1][1] if i else 0.), (V[i + 1][0] if i + 1 < len(V) else len(x) / SR); lo, hi = max(left, a - .3), min(right, b + .3); on, off = a, b
        while on - .01 > lo and e[min(len(e) - 1, int((on - .01) * 100))] > floor: on -= .01
        while off + .01 < hi and e[min(len(e) - 1, int((off + .01) * 100))] > floor: off += .01
        if i and on - V[i - 1][1] < .02: on = (V[i - 1][1] + a) / 2; out[-1].offset_s = min(out[-1].offset_s, on)
        out.append(SimpleNamespace(onset_s=on, offset_s=max(off, b), vowel_core_start_s=a, vowel_core_end_s=b))
    for p, q in zip(out[:-1], out[1:]):
        if p.offset_s > q.onset_s: p.offset_s = q.onset_s = max(p.vowel_core_end_s, min(q.vowel_core_start_s, (p.vowel_core_end_s + q.vowel_core_start_s) / 2))
    return out
