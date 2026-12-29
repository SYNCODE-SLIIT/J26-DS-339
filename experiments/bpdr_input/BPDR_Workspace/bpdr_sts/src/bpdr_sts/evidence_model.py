"""Melody Evidence Model: how much real tune is in this voice, moment by moment, and is each written note right?

A small Transformer reads the pitch, voicing and loudness curves. It gives pitch evidence and timing evidence every 80 ms, and one correction per note
to the simple note method. The correction starts at zero, so the model can only win by adding something.
"""
import numpy as np
import torch
from torch import nn

STEP = 4                                                               # frames of 20 ms in one model step


def inputs(c: np.ndarray, v: np.ndarray, e: np.ndarray) -> np.ndarray:
    """frames x 6. No absolute pitch height and no absolute loudness."""
    v = np.asarray(v, bool) & np.isfinite(c); i = np.flatnonzero(v); full = np.interp(np.arange(len(c)), i, np.asarray(c)[i]) if len(i) else np.zeros(len(c)); w = np.r_[np.repeat(full[:1], 5), full[:-5]] if len(c) > 5 else full
    e = np.asarray(e, float); return np.stack([np.clip((full - np.median(full)) / 600, -3, 3), np.clip(np.diff(full, prepend=full[:1]) / 50, -3, 3), np.clip((full - w) / 100, -4, 4), np.exp(-np.abs(full - w) / 40), v, np.clip((e - np.percentile(e, 95)) / 20, -3, 0)], 1).astype(np.float32)


class EvidenceModel(nn.Module):
    def __init__(self, n_simple: int = 9, d: int = 64, layers: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(6, d, 7, padding=3), nn.GELU(), nn.Conv1d(d, d, STEP, stride=STEP)); self.place = nn.Conv1d(d, d, 9, padding=4, groups=d)
        self.body = nn.TransformerEncoder(self._layer(d), layers, enable_nested_tensor=False); self.norm = nn.LayerNorm(d)
        self.evidence = nn.Linear(d, 2); self.note = nn.Sequential(nn.Linear(d + 2 + n_simple, d), nn.GELU(), nn.Dropout(.2), nn.Linear(d, 1)); nn.init.zeros_(self.note[-1].weight); nn.init.zeros_(self.note[-1].bias)

    @staticmethod
    def _layer(d: int) -> nn.Module:
        y = nn.TransformerEncoderLayer(d, 4, 2 * d, .1, batch_first=True, norm_first=True); y.self_attn.dropout = 0.0; return y            # no dropout inside attention: several times faster on a processor

    def forward(self, x: torch.Tensor, pad: torch.Tensor):
        """x: batch x frames x 6 (frames a multiple of STEP); pad: batch x steps, True where empty."""
        h = self.stem(x.transpose(1, 2)) * (~pad).unsqueeze(1); h = (h + self.place(h)).transpose(1, 2); h = self.norm(self.body(h, src_key_padding_mask=pad)); return h, self.evidence(h)

    def notes(self, h: torch.Tensor, ev: torch.Tensor, span: torch.Tensor, simple: torch.Tensor) -> torch.Tensor:
        """span: batch x notes x steps weights that sum to 1. Returns the correction for each note."""
        return self.note(torch.cat([span @ h, torch.sigmoid(span @ ev), simple], -1)).squeeze(-1)


def pooled(ev: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    k = (~pad).float().unsqueeze(-1); return (ev * k).sum(1) / k.sum(1).clamp(min=1)
