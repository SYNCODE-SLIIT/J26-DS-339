"""R12: one chord per half bar, optionally told where the melody repeats or how fast the song is. Registered in p5a.auto.MODELS.
python -m p5a.halfbar tempo     once per build, before training J_half_tempo: writes store/bpm.json
"""
import json
import pickle
import sys

import numpy as np
import torch
from torch import nn

from .models import BeatTransformer


def units(pos):
    """Number of the half bar each beat belongs to: beats 1-2, 3-4 (5-6)."""
    return ((pos % 2 == 0).long().cumsum(1) - 1).clamp(min=0)


def pool(x, pos, ok):
    """Mean of x over the half bar of each beat, ignoring padding."""
    u, w = units(pos)[..., None], ok[..., None].float()
    s = torch.zeros_like(x).scatter_add_(1, u.expand_as(x), x * w)
    n = torch.zeros_like(w).scatter_add_(1, u, w)
    return (s / n.clamp(min=1)).gather(1, u.expand_as(x))


def repeats(b, th=0.7, scramble=False):
    """R[i, j] > 0 if beat j has the same place in a bar that repeats the melody of beat i's bar, by the rule of p5a.structure
    (best four-bar match, cosine >= th, at least four bars apart). Rows sum to 1, or to 0 without a repeat. Uses the melody only.
    scramble=True links the wrong bars instead, the same number of them."""
    from .structure import bars, similar
    n, T = b["pos"].shape
    R = np.zeros((n, T, T), np.float32)
    for k in range(n):
        t = int(b["ok"][k].sum())
        B = bars(b["pos"][k, :t].cpu().numpy())
        if len(B) < 8:
            continue
        D = similar(b["X"][k, :t].cpu().numpy(), B)
        D = np.where(D >= th, D, 0)
        if scramble:
            p = np.random.default_rng(len(B)).permutation(len(B))
            D = D[p][:, p]
        D = D / np.maximum(D.sum(1, keepdims=True), 1e-9)
        for o in range(4):
            R[k][np.ix_(B + o, B + o)] = D
    return torch.from_numpy(R).to(b["X"].device)


class HalfBar(BeatTransformer):
    """The masked Transformer, but all beats of a half bar share one prediction. New layers start at zero, so with the same
    first-stage weights every variant starts from the same model."""
    scramble = False

    def __init__(self, rep=False, tempo=False, **kw):
        super().__init__(masked=True, **kw)
        d = self.head.in_features
        self.rep = nn.ModuleList(nn.Linear(d, d) for _ in range(2)) if rep else None  # after the 2nd and the last layer
        self.rep_norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(2)) if rep else None
        self.tempo = nn.Linear(6, d) if tempo else None
        for m in [*(self.rep or []), *([self.tempo] if tempo else [])]:
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def encode(self, b, known=None, drop_genre=None):
        x = self.inp(b["X"])
        x = x + self.conv(x.transpose(1, 2)).transpose(1, 2) + self.pos(b["pos"]) + self.meter(b["meter"].clamp(0, 12))
        if known is None:
            known = torch.full_like(b["y"], 84)
        else:  # a half bar is given completely or not at all, or its other beat would give the answer away
            hidden = pool((known == 84).float()[..., None], b["pos"], b["ok"])[..., 0] > 0
            known = torch.where(hidden, 84, known)
        x = x + self.chord(known)
        if self.tempo is not None:
            t = torch.log2(b["tempo"].clamp(50, 200) / 110)
            g = torch.stack([t] + [(t - c).clamp(min=0) for c in (-.6, -.3, 0, .3, .6)], 1)
            x = x + self.tempo(g)[:, None]
        x = self.drop(x)
        R = repeats(b, scramble=self.scramble) if self.rep is not None else None
        for i, m in enumerate(self.blocks):
            x = m(x, b["ok"])
            if R is not None and i in (1, len(self.blocks) - 1):
                k = int(i > 1)
                has = (R.sum(2, keepdim=True) > 0).float()
                x = x + self.drop(self.rep[k](R @ self.rep_norm[k](x)) * has)
        return pool(self.norm(x), b["pos"], b["ok"])


def add_tempo(c, songs=None):
    """Gives a corpus the tempo of each of its songs. `songs`: prepared validation or test songs; None: the training store."""
    from .auto import STORE
    t = json.loads((STORE / "bpm.json").read_text())
    v = [t["eval"][p["id"]] for p in songs] if songs is not None else t["train"]
    c.tempo = torch.tensor(v, dtype=torch.float32)
    return c


if __name__ == "__main__":
    from .auto import AUTO, STORE, evals
    from .keyfinder import setup
    train = setup()[0]
    off, src = (np.load(STORE / "index.npz")[k] for k in ("off", "source"))
    assert [len(s["pos"]) for s in train] == np.diff(off)[:len(train)].tolist() and (src == 0).sum() == len(train), "songs do not line up with the store"
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    E = evals()
    out = dict(train=[float(s["stats"]["bpm"]) for s in train], eval={p["id"]: float(S[p["id"]]["stats"]["bpm"]) for k in E for p in E[k]})
    (STORE / "bpm.json").write_text(json.dumps(out))
    print(len(out["train"]), "training songs,", len(out["eval"]), "validation and test songs; tempo quartiles", np.percentile(out["train"], [0, 25, 50, 75, 100]).round())
