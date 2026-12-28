"""Models. All return per-beat logits over 84 chords. None receives reference chords except `known` in MaskedChord."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .dataset import F_DIM


class Block(nn.Module):
    """Pre-norm self-attention with a learned relative-beat bias, plus optional FiLM conditioning."""

    def __init__(self, d, h, drop, max_rel=64, film=False):
        super().__init__()
        self.h, self.max_rel = h, max_rel
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.rel = nn.Parameter(torch.zeros(h, 2 * max_rel + 1))
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)
        self.film = nn.Linear(d, 4 * d) if film else None
        if film:
            nn.init.zeros_(self.film.weight), nn.init.zeros_(self.film.bias)

    def forward(self, x, ok, g=None):
        B, T, D = x.shape
        s1 = b1 = s2 = b2 = 0
        if self.film is not None and g is not None:
            s1, b1, s2, b2 = self.film(g)[:, None].chunk(4, -1)
        q, k, v = self.qkv(self.n1(x) * (1 + s1) + b1).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        i = torch.arange(T, device=x.device)
        bias = self.rel[:, (i[None] - i[:, None]).clamp(-self.max_rel, self.max_rel) + self.max_rel]
        bias = bias[None].expand(B, -1, -1, -1).masked_fill(~ok[:, None, None, :], -1e4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.n2(x) * (1 + s2) + b2))


class BeatTransformer(nn.Module):
    """Melody features are already aligned to beats, so no alignment has to be learned."""

    def __init__(self, d=192, h=6, layers=4, drop=0.25, genre=None, conv=True, masked=False):
        super().__init__()
        self.genre_mode, self.masked = genre, masked
        self.inp = nn.Sequential(nn.Linear(F_DIM, d), nn.LayerNorm(d), nn.GELU())
        self.conv = nn.Conv1d(d, d, 5, padding=2, groups=d) if conv else None
        self.pos, self.meter = nn.Embedding(8, d), nn.Embedding(13, d)
        if genre:
            self.g = nn.Linear(14, d, bias=False)
            self.null = nn.Parameter(torch.zeros(d))
        if masked:
            self.chord = nn.Embedding(85, d)
        self.blocks = nn.ModuleList(Block(d, h, drop, film=genre == "film") for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 84)
        self.drop = nn.Dropout(drop)

    def encode(self, b, known=None, drop_genre=None):
        x = self.inp(b["X"])
        if self.conv is not None:
            x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.pos(b["pos"]) + self.meter(b["meter"].clamp(0, 12))
        g = None
        if self.genre_mode:
            w = b["genre"] / b["genre"].sum(1, keepdim=True).clamp_min(1)
            none = b["genre"].sum(1) == 0
            if drop_genre is not None:
                none = none | drop_genre
            g = torch.where(none[:, None], self.null[None], self.g(w))
            if self.genre_mode == "add":
                x = x + g[:, None]
        if self.masked:
            x = x + self.chord(known if known is not None else torch.full_like(b["y"], 84))
        x = self.drop(x)
        for m in self.blocks:
            x = m(x, b["ok"], g)
        return self.norm(x)

    def forward(self, b, known=None, drop_genre=None):
        return self.head(self.encode(b, known, drop_genre))


class NoteEncDec(nn.Module):
    """Phase 3 style: a note-token encoder and beat queries that cross-attend, optionally with the Gaussian beat bias."""

    def __init__(self, d=128, h=4, layers=2, drop=0.1, temporal=True, sigma=2.0):
        super().__init__()
        self.h, self.temporal, self.sigma = h, temporal, sigma
        self.pc, self.cont = nn.Embedding(12, d), nn.Linear(3, d)
        self.pos, self.meter, self.beat = nn.Embedding(8, d), nn.Embedding(13, d), nn.Linear(1, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, 4 * d, drop, batch_first=True), layers,
                                         enable_nested_tensor=False)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, h, 4 * d, drop, batch_first=True), layers)
        self.head = nn.Linear(d, 84)

    @staticmethod
    def pe(t, d):
        f = torch.exp(torch.arange(0, d, 2, device=t.device) * (-math.log(1e4) / d))
        a = t[..., None] * f
        return torch.stack([a.sin(), a.cos()], -1).flatten(-2)

    def forward(self, b, **_):
        n, ok = b["notes"], b["note_ok"].clone()
        ok[:, 0] = True
        d = self.pc.embedding_dim
        on, dur = n[..., 0], (n[..., 1] - n[..., 0]).clamp(0, 16)
        x = self.pc(n[..., 2].long().clamp(0, 11)) + self.cont(torch.stack([on % 1, dur, n[..., 3]], -1)) + self.pe(on, d)
        mem = self.enc(x, src_key_padding_mask=~ok)
        B, T = b["pos"].shape
        t = torch.arange(T, device=n.device, dtype=torch.float32)[None].expand(B, T)
        q = self.pos(b["pos"]) + self.meter(b["meter"].clamp(0, 12)) + self.pe(t, d)
        bias = None
        if self.temporal:
            c = t[:, :, None] + 0.5
            gap = torch.relu(on[:, None] - c) + torch.relu(c - n[..., 1][:, None])
            bias = (-(gap ** 2) / (2 * self.sigma ** 2)).repeat_interleave(self.h, 0)
        pad = torch.zeros_like(ok, dtype=torch.float32).masked_fill(~ok, float("-inf"))
        tpad = torch.zeros_like(b["ok"], dtype=torch.float32).masked_fill(~b["ok"], float("-inf"))
        return self.head(self.dec(q, mem, memory_mask=bias, tgt_key_padding_mask=tpad, memory_key_padding_mask=pad))


class CRF(nn.Module):
    """Linear-chain layer whose stay/change score depends on the beat position."""

    def __init__(self, init=None):
        super().__init__()
        self.move = nn.Parameter(torch.zeros(84, 84) if init is None else init.clone())
        self.stay = nn.Parameter(torch.full((8,), 1.0))

    def trans(self, pos):
        eye = torch.eye(84, device=pos.device)
        return self.move[None] * (1 - eye) + self.stay[pos][:, None, None] * eye

    def nll(self, logits, y, pos, ok):
        """Marginal likelihood: unlabelled beats are summed over rather than guessed."""
        B, T, C = logits.shape
        known = y >= 0
        pen = torch.zeros_like(logits).masked_fill(known[..., None] & (F.one_hot(y.clamp(min=0), C) == 0), -1e4)
        a, n = logits[:, 0], logits[:, 0] + pen[:, 0]
        for t in range(1, T):
            M = self.trans(pos[:, t])
            a2 = torch.logsumexp(a[:, :, None] + M, 1) + logits[:, t]
            n2 = torch.logsumexp(n[:, :, None] + M, 1) + logits[:, t] + pen[:, t]
            a, n = torch.where(ok[:, t, None], a2, a), torch.where(ok[:, t, None], n2, n)
        return (torch.logsumexp(a, 1) - torch.logsumexp(n, 1)).sum() / known.sum().clamp(min=1)

    @torch.no_grad()
    def decode(self, logits, pos):
        """Viterbi for one sequence (T, 84)."""
        M = self.trans(pos)
        v, back = logits[0], []
        for t in range(1, len(logits)):
            s, i = (v[:, None] + M[t]).max(0)
            back.append(i)
            v = s + logits[t]
        p = [v.argmax()]
        for i in reversed(back):
            p.append(i[p[-1]])
        return torch.stack(p[::-1])


def n_params(m):
    return sum(p.numel() for p in m.parameters())
