"""Which notes did the person mean? A small trained network looks at every note between its neighbours and picks one of seven semitones around today's reading, with a chance for each.
Trained on real hums and the written tunes they follow (tools/one_try_reader.py). NOT used in the app: it does not know the key the chords use, so voice and band clashed, and it did not beat the app's own reading (tools/check_agree.py). The model file is kept in models/hum_reader/off/."""
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from .note_repair import PROFILES, decode_notes

FILE = Path(__file__).resolve().parents[2] / "models" / "hum_reader" / "notes.pt"; CAND = np.arange(-3, 4); _KEPT: Dict[str, Any] = {}


def views(notes: Sequence[Dict[str, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """notes x 7 semitones x 15 numbers, and today's reading (midi)"""
    a = np.array([x["cents"] for x in notes]) / 100; on = np.array([x["on"] for x in notes]); dur = np.array([x["off"] for x in notes]) - on; d = decode_notes(100 * a, dur, onsets_s=on); y = d["semitones"].astype(int); c = y[:, None] + CAND[None]; e = a[:, None] - d["tuning_cents"] / 100 - c; one = lambda z: np.repeat(np.asarray(z, float)[:, None], 7, 1); s = np.diff(y); pr = np.log(PROFILES[d["key_mode"]][(c + 69 - d["key_pc"]) % 12])
    return np.stack([e, abs(e), abs(e), abs(e), e, e, pr, one(0 * a), one(np.log(np.maximum(dur, .05))), (np.r_[0, s][:, None] + CAND) / 6, (np.r_[s, 0][:, None] - CAND) / 6, one(0 * a + 1), one((y - np.median(y)) / 6), np.repeat((CAND == 0)[None], len(a), 0), one(d["margin"].clip(0, 8) / 8)], 2).astype(np.float32), y + 69


class MeantNotes(nn.Module):
    def __init__(self, F: int = 15, d: int = 32) -> None:
        super().__init__(); self.a = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, d), nn.GELU()); self.g = nn.GRU(7 * d, d, batch_first=True, bidirectional=True); self.o = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(.2), nn.Linear(d, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.a(x); g = self.g(h.flatten(2))[0]; return self.o(torch.cat([h, g[:, :, None].expand(-1, -1, 7, -1)], 3))[..., 0] + 2.5 * x[..., 13]      # starts from today's reading


@torch.no_grad()
def meant(notes: Sequence[Dict[str, float]], path: Optional[Path] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """midi numbers and the chance of each, or None without a model file"""
    path = path or FILE
    if len(notes) < 5 or not path.is_file(): return None
    tag = f"{path}{path.stat().st_mtime_ns}"
    if tag not in _KEPT:
        M = []
        for s in torch.load(path, map_location="cpu", weights_only=True)["nets"]: m = MeantNotes(); m.load_state_dict(s); M.append(m.eval())
        _KEPT.clear(); _KEPT[tag] = M
    x, y = views(notes); p = np.mean([torch.softmax(m(torch.from_numpy(x)[None])[0], 1).numpy() for m in _KEPT[tag]], 0); return y + p.argmax(1) - 3, p.max(1)
