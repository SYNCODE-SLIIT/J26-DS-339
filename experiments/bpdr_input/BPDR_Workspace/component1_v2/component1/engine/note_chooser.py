"""Which semitone did the person mean? A small Transformer that looks at all notes of one hum together (three trained copies, averaged).

It sees how far each note is from a semitone, how it moves, its length, and the intervals between all pairs of notes; never the pitch itself, so the key does not matter.
Learned from HumTrans hums with their written tunes, so it is used only when the recording is recognised as humming: on singing it did harm.
Choosing the meant note with a Transformer is known from others (for example BERT-APC, arXiv 2511.20006). Training: bpdr_sts/tools/chooser.py and train_chooser_final.py.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn

NUM, CLASSES = 11, 5                    # numbers for each note; answers: 2 semitones lower to 2 higher than the nearest one
_MODELS: List["Chooser"] = []


def facts(T: np.ndarray, t: np.ndarray, f: np.ndarray, v: np.ndarray, e: np.ndarray) -> np.ndarray:
    """T: start, length, sung pitch. t, f, v, e: time, pitch in Hz, voiced, loudness in dB of the whole recording"""
    s = 12 * np.log2(np.where(np.asarray(v, bool) & (np.nan_to_num(f) > 0), np.nan_to_num(f), np.nan) / 440) + 69; X = []
    for i, (a, d, p) in enumerate(T):
        def mid(u: float, w: float) -> float: q = s[(t >= a + u * d) & (t < a + w * d)]; q = q[np.isfinite(q)]; return float(np.clip(np.median(q) - p, -1.5, 1.5)) if len(q) else 0.
        k = (t >= a + .15 * d) & (t < a + .9 * d); q = s[k]; q = q[np.isfinite(q)]; b = T[i + 1, 0] - a if i + 1 < len(T) else d
        X.append([np.sin(2 * np.pi * p), np.cos(2 * np.pi * p), 2 * (p - np.round(p)), np.log(max(d, .03) / .3), np.log(max(b, .03) / .3), mid(.05, .3), mid(.35, .65), mid(.7, .95), min(1., float(np.std(q))) if len(q) else 1., len(q) / max(1, k.sum()), float(np.clip((np.max(e[k]) - np.percentile(e, 95)) / 20, -2, 1)) if k.any() else -2.])
    return np.array(X, np.float32).reshape(-1, NUM)


class Chooser(nn.Module):
    """attention between notes that knows the interval between them, and how many notes lie between"""
    def __init__(self, d: int = 96, heads: int = 4, layers: int = 3, drop: float = .15) -> None:
        super().__init__(); self.h = heads; self.inp = nn.Sequential(nn.Linear(NUM, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d)); self.pair = nn.Sequential(nn.Linear(18, 48), nn.GELU(), nn.Linear(48, heads)); self.val = nn.Linear(18, d)
        self.L = nn.ModuleList([nn.ModuleDict(dict(n1=nn.LayerNorm(d), q=nn.Linear(d, 3 * d), o=nn.Linear(d, d), n2=nn.LayerNorm(d), f=nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d)))) for _ in range(layers)]); self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, CLASSES))
    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """x: 1 x notes x numbers, p: 1 x notes, pitch in semitones"""
        g = p[:, :, None] - p[:, None, :]; c = 2 * np.pi * g[..., None] * torch.arange(1, 7) / 12; i = torch.arange(x.shape[1]); n = (i[:, None] - i[None]).float()[None].expand_as(g); w = 2 * np.pi * g
        E = torch.cat([torch.sin(c), torch.cos(c), torch.sin(w)[..., None], torch.cos(w)[..., None], (g / 12).clamp(-2, 2)[..., None], torch.exp(-g.abs())[..., None], torch.exp(-n.abs() / 3)[..., None], (n / 16).clamp(-1.5, 1.5)[..., None]], -1); B = self.pair(E).permute(0, 3, 1, 2); u = self.val(E); u = u.view(*u.shape[:3], self.h, -1); h = self.inp(x)
        for l in self.L:
            q, k, v = (z.view(*z.shape[:2], self.h, -1).transpose(1, 2) for z in l["q"](l["n1"](h)).chunk(3, -1)); a = ((q @ k.transpose(2, 3)) / q.shape[-1] ** .5 + B).softmax(-1); z = a @ v + torch.einsum("bhij,bijhd->bhid", a, u); h = h + l["o"](z.transpose(1, 2).flatten(2)); h = h + l["f"](l["n2"](h))
        return self.out(h)


def models() -> List[Chooser]:
    if not _MODELS:
        with np.load(Path(__file__).with_name("note_choosers.npz")) as z:
            for i in "012": m = Chooser(); m.load_state_dict({k[2:]: torch.from_numpy(z[k]) for k in z.files if k[0] == i}); _MODELS.append(m.eval())
    return _MODELS

def choose(T: np.ndarray, t: np.ndarray, f: np.ndarray, v: np.ndarray, e: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """the same notes, with the pitch of the changed ones on the semitone that was probably meant; which ones changed; and how certain it is on average (0 to 1). Talking gives about .56, real tunes .77 to .88"""
    X, p = torch.from_numpy(facts(T, t, f, v, e))[None], torch.from_numpy(T[:, 2].astype(np.float32))[None]
    with torch.no_grad(): P = np.mean([m(X, p)[0].softmax(-1).numpy() for m in models()], 0)
    if not np.isfinite(P).all(): raise ValueError("no usable answer")
    c = P.argmax(1) - CLASSES // 2; k = c != 0; out = T.copy(); out[k, 2] = np.round(T[k, 2]) + c[k]; return out, k, float(P.max(1).mean())
