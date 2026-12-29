"""One Tune: one Transformer for all three ways a tune can reach us.

Every hummed note, ready-tune note or spoken syllable is one slot. A slot has a timing stream (length, gap, pause) and a pitch stream (what was
hummed, if anything), kept apart as in BPDR, and a clue type: NONE (speech only), HUM (may be wrong) or EXACT (ready tune).
For every slot, in order, the model gives: keep / join to the last note / drop, the note, the length to the next note in quarter beats; and the key.
With clue NONE it writes a plausible tune: speech alone does not contain the tune the person has in mind.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

NONE, HUM, EXACT = 0, 1, 2
KEEP, JOIN, DROP = 0, 1, 2
HALF = 18                      # notes are classes -18..18 semitones around the middle of the clue
NP, NL, NB = 2 * HALF + 1, 16, 16
MAX_SLOTS = 96


@dataclass(frozen=True)
class Config:
    streams: str = "split"     # "split" = timing and pitch encoded apart (BPDR idea); "mixed" = same size, one stream
    d: int = 128
    heads: int = 4
    side: int = 2              # layers per stream
    joint: int = 1
    dec: int = 3
    drop: float = 0.15
    hints: bool = False        # also read what the rule method (note_repair.decode_notes) thinks: its note, how sure it is, its key


def middle(cents: np.ndarray) -> float:
    """The clue's centre, rounded to a semitone, so that the model never sees the absolute key."""
    c = np.asarray(cents, float); c = c[np.isfinite(c)]
    return 100.0 * float(np.round(np.median(c) / 100.0)) if len(c) else 0.0


def features(on: np.ndarray, off: np.ndarray, cents: Optional[np.ndarray], clue: int, pause: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(timing features n x 8, pitch features n x 7). Only what is known at run time goes in."""
    on, off = np.asarray(on, float), np.asarray(off, float); n = len(on); ioi = np.diff(on, append=on[-1] + max(off[-1] - on[-1], .1)); mid = float(np.median(ioi[:-1])) if n > 1 else float(ioi[0]); mid = max(mid, .05)
    gap = np.clip(np.append(on[1:] - off[:-1], .5), 0, 1.5); lr = lambda v: np.clip(np.log2(np.maximum(v, .02) / mid), -4, 4)
    tim = np.stack([lr(ioi), lr(off - on), gap / mid * .5, (gap > .25).astype(float), np.full(n, np.log2(mid)), np.zeros(n) if pause is None else np.asarray(pause, float), np.arange(n) / 32.0, (n - np.arange(n)) / 32.0], 1)
    if cents is None or clue == NONE:
        return tim.astype(np.float32), np.zeros((n, 7), np.float32)
    c = (np.asarray(cents, float) - middle(cents)) / 100.0; r = c - np.round(c); prev = np.diff(c, prepend=c[0]); nxt = np.diff(c, append=c[-1])
    return tim.astype(np.float32), np.stack([c / 6, np.sin(2 * np.pi * c), np.cos(2 * np.pi * c), np.clip(prev, -14, 14) / 6, np.clip(nxt, -14, 14) / 6, r, np.ones(n)], 1).astype(np.float32)


def hints(cents: np.ndarray, on: np.ndarray, off: np.ndarray) -> np.ndarray:
    """n x 27: the rule method's note around the middle, its certainty, its soft answer, and its key (relative to the middle) weighted by certainty."""
    from .note_repair import decode_notes
    c = np.asarray(cents, float); d = decode_notes(c, np.asarray(off) - np.asarray(on), onsets_s=np.asarray(on)); mid = middle(c) / 100.0; k = np.zeros((len(c), 24)); k[:, int(d["key_pc"] - 9 - mid) % 12 + 12 * (d["key_mode"] == "minor")] = d["key_probability"]
    return np.concatenate([np.stack([(d["semitones"] - mid) / 6, np.clip(d["margin"], 0, 8) / 4, (d["expected_cents"] / 100.0 - mid) / 6], 1), k], 1).astype(np.float32)


def _stack(cfg: Config, layers: int) -> nn.TransformerEncoder:
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(cfg.d, cfg.heads, 3 * cfg.d, cfg.drop, "gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)


class OneTune(nn.Module):
    def __init__(self, cfg: Config = Config()) -> None:
        super().__init__(); self.cfg = cfg; d = cfg.d; pd = 34 if cfg.hints else 7
        self.pos = nn.Embedding(MAX_SLOTS, d); self.clue = nn.Embedding(3, d)
        if cfg.streams == "split":
            self.tin, self.pin = nn.Linear(8, d), nn.Linear(pd, d); self.tenc, self.penc = _stack(cfg, cfg.side), _stack(cfg, cfg.side); self.fuse = nn.Linear(2 * d, d)
        else:
            self.xin = nn.Linear(8 + pd, d); self.xenc = _stack(cfg, 2 * cfg.side); self.fuse = nn.Linear(d, 2 * d); self.back = nn.Linear(2 * d, d)
        self.joint = _stack(cfg, cfg.joint); self.dec = _stack(cfg, cfg.dec)
        self.e_note, self.e_act, self.e_len, self.e_bar = nn.Embedding(NP + 1, d), nn.Embedding(4, d), nn.Embedding(NL + 1, d), nn.Embedding(NB, d)
        self.h_act, self.h_note, self.h_len = nn.Linear(d, 3), nn.Linear(d, NP), nn.Linear(d, NL); self.h_key, self.h_bar = nn.Linear(d, 24), nn.Linear(d, NB)
        self.near = nn.Parameter(torch.tensor([0.0, 0.3, 3.0])); self.far = nn.Parameter(torch.tensor([0.0, 6.0, 40.0]))      # cost of leaving the clue: slope and ceiling
        self.register_buffer("cls", torch.arange(-HALF, HALF + 1).float())
        if cfg.hints:                                                  # notes as symbols, a first guess of every note, and a key read from all notes together
            self.e_near, self.e_rule, self.e_pc = nn.Embedding(NP, d), nn.Embedding(NP, d), nn.Embedding(12, d); self.guess = nn.Linear(d, NP)
            from .note_repair import PROFILES
            self.profile = nn.Parameter(torch.tensor(np.log(np.stack([PROFILES["major"], PROFILES["minor"]])), dtype=torch.float32)); self.sharp, self.trust = nn.Parameter(torch.tensor(2.0)), nn.Parameter(torch.tensor(1.0))
            self.register_buffer("pc", torch.arange(-HALF, HALF + 1) % 12); self.register_buffer("turn", (torch.arange(12)[None, :] - torch.arange(12)[:, None]) % 12)

    def encode(self, tim: torch.Tensor, pit: torch.Tensor, clue: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        p = self.pos(torch.arange(tim.shape[1])) + self.clue(clue)[:, None]; s = 0.0
        if self.cfg.hints:
            near, rule = ((pit[..., j] * 6).round().long().clamp(-HALF, HALF) + HALF for j in (0, 7)); s = (self.e_near(near) + self.e_rule(rule) + self.e_pc(self.pc[rule])) * pit[..., 6:7]
        if self.cfg.streams == "split":
            h = self.fuse(torch.cat([self.tenc(self.tin(tim) + p, src_key_padding_mask=pad), self.penc(self.pin(pit) + p + s, src_key_padding_mask=pad)], -1))
        else:
            h = self.back(F.gelu(self.fuse(self.xenc(self.xin(torch.cat([tim, pit], -1)) + p + s, src_key_padding_mask=pad))))
        return self.joint(h + p, src_key_padding_mask=pad)

    def first_guess(self, h: torch.Tensor, pit: torch.Tensor, clue: torch.Tensor) -> torch.Tensor:
        return self.guess(h) - self._cost(pit, clue) * pit[..., 6:7]

    def _cost(self, pit: torch.Tensor, clue: torch.Tensor) -> torch.Tensor:
        d = (self.cls - (pit[..., 7:8] if self.cfg.hints else pit[..., :1]) * 6).abs(); return torch.minimum(F.softplus(self.near[clue])[:, None, None] * d ** 2, F.softplus(self.far[clue])[:, None, None])

    def globals(self, h: torch.Tensor, pad: torch.Tensor, tim: Optional[torch.Tensor] = None, pit: Optional[torch.Tensor] = None, clue: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        w = (~pad).float()[..., None]; g = (h * w).sum(1) / w.sum(1); key = self.h_key(g)
        if self.cfg.hints:
            q = self.first_guess(h, pit, clue).softmax(-1) * w * torch.exp2(tim[..., 1:2].clamp(-2, 2)); hist = torch.zeros(len(h), 12).index_add(1, self.pc, q.sum(1)); hist = hist / hist.sum(1, keepdim=True)
            key = key + F.softplus(self.sharp) * 8 * torch.cat([hist @ self.profile[m][self.turn].T for m in (0, 1)], 1) + F.softplus(self.trust) * 3 * pit[:, 0, 10:]
        return key, self.h_bar(g)

    def decode(self, h: torch.Tensor, pit: torch.Tensor, clue: torch.Tensor, pad: torch.Tensor, note: torch.Tensor, act: torch.Tensor, length: torch.Tensor, bar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """note/act/length are the PREVIOUS slot's answers (shifted); bar is where in the bar the next kept note starts."""
        n = h.shape[1]; mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1); z = self.dec(h + self.e_note(note) + self.e_act(act) + self.e_len(length) + self.e_bar(bar), mask=mask, src_key_padding_mask=pad)
        return self.h_act(z), self.h_note(z) - self._cost(pit, clue) * pit[..., 6:7], self.h_len(z)


def shift(note: torch.Tensor, act: torch.Tensor, length: torch.Tensor, first: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Teacher forcing inputs. A joined or dropped slot repeats the last kept note; bar position moves only on kept notes."""
    B, n = note.shape; pn, pa, pl, pb = torch.full((B, n), NP), torch.full((B, n), 3), torch.full((B, n), NL), torch.zeros(B, n, dtype=torch.long); a, b, l, bar = pn[:, 0].clone(), pa[:, 0].clone(), pl[:, 0].clone(), first.clone()
    for i in range(n):
        pn[:, i], pa[:, i], pl[:, i], pb[:, i] = a, b, l, bar; k = act[:, i] == KEEP; a = torch.where(k, note[:, i], a); l = torch.where(k, length[:, i], l); bar = torch.where(k, (bar + length[:, i] + 1) % NB, bar); b = act[:, i]
    return pn, pa, pl, pb


@torch.no_grad()
def write(model: OneTune, tim: np.ndarray, pit: np.ndarray, clue: int, tries: int = 1, heat: float = 0.0, seed: int = 0) -> List[Dict[str, Any]]:
    """tries answers, slot by slot (batched). heat 0 = the single most likely choice at each step."""
    g = torch.Generator().manual_seed(seed); model.eval(); n = len(tim); one = lambda x: torch.from_numpy(x)[None].expand(tries, -1, -1); T, P, C = one(tim), one(pit), torch.full((tries,), clue); pad = torch.zeros(tries, n, dtype=torch.bool); h = model.encode(T, P, C, pad); key, bar0 = model.globals(h, pad, T, P, C)
    def pick(lg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lp = lg.log_softmax(-1); k = lp.argmax(-1) if heat <= 0 else torch.multinomial((lg / heat).softmax(-1), 1, generator=g)[:, 0]; return k, lp.gather(-1, k[:, None])[:, 0]
    first = bar0.argmax(-1); note, act, ln = (torch.zeros(tries, n, dtype=torch.long) for _ in range(3)); lp = torch.zeros(tries)
    for i in range(n):
        q = shift(note, act, ln, first); A, N, L = model.decode(h[:, :i + 1], P[:, :i + 1], C, pad[:, :i + 1], *(v[:, :i + 1] for v in q)); la = A[:, -1].clone()
        if i == 0: la[:, JOIN] = -1e9
        act[:, i], a = pick(la); note[:, i], b = pick(N[:, -1]); ln[:, i], c = pick(L[:, -1]); lp += a + (act[:, i] == KEEP) * (b + .3 * c)
    return [dict(note=(note[j] - HALF).numpy(), act=act[j].numpy(), length=(ln[j] + 1).numpy(), first=int(first[j]), key=int(key[j].argmax()), key_p=float(key[j].softmax(-1).max()), logp=float(lp[j])) for j in range(tries)]


def save(model: OneTune, path: Any, **info: Any) -> None:
    torch.save(dict(config=asdict(model.cfg), state=model.state_dict(), info=info), path)


def load(path: Any) -> OneTune:
    z = torch.load(path, map_location="cpu", weights_only=True); m = OneTune(Config(**z["config"])); m.load_state_dict(z["state"]); return m.eval()
