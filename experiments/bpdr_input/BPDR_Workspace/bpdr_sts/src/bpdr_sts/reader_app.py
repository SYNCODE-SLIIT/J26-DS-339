"""The Hum Reader as the app uses it: notes, then possible beats and keys with an honest chance for each. All three models live in one file.
Without that file the app keeps working with the older rules."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from . import beat_judge as B, hum_reader as H, key_judge as K

FILE = Path(__file__).resolve().parents[2] / "models" / "hum_reader" / "app.pt"; SURE_KEY = .7; MOST_NOTES = 400
_KEPT: Dict[str, Any] = {}


class Reader:
    def __init__(self, saved: Dict[str, Any]) -> None:
        def net(kind: Any, state: Dict[str, Any]) -> Any: m = kind(); m.load_state_dict(state); return m.eval()
        self.cut = float(saved["cut"]); self.finder = net(H.HumReader, saved["finder"]); self.beats = [net(B.BeatJudge, s) for s in saved["beat"]]; self.keys = [net(K.KeyJudge, s) for s in saved["key"]]; self.name = saved.get("name", "")

    @torch.no_grad()
    def notes(self, x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, db: np.ndarray) -> List[Dict[str, Any]]:
        p = torch.sigmoid(self.finder(torch.from_numpy(H.features(x, sr, t, f0, voiced))[None]))[0].numpy(); return H.with_pitch(H.to_notes(p[:, 0], p[:, 1], self.cut), t, f0, voiced, db)

    @torch.no_grad()
    def judge(self, notes: Sequence[Dict[str, float]]) -> Dict[str, Any]:
        """keys: all 24, best first; beats: up to 4 that are clearly different, best first. Each has its chance."""
        notes = list(notes)[:MOST_NOTES]; there = torch.ones(1, len(notes)); on = np.array([n["on"] for n in notes])
        k = np.mean([torch.softmax(m(torch.from_numpy(K.views(notes))[None], there), 1)[0].numpy() for m in self.keys], 0); F, G, A = B.views(notes); F, G = torch.from_numpy(F), torch.from_numpy(G)
        p = np.mean([torch.softmax(torch.cat([m(F[i:i + 24][None], G[i:i + 24][None], there) for i in range(0, len(F), 24)], 1), 1)[0].numpy() for m in self.beats], 0); left = p.copy(); beats = []
        for _ in range(4):
            i, c, _ = B.together(left, A, on)
            if left[i] <= 0 and beats: break
            x = (on[None] - A[:, 1:2]) * A[:, :1] / 60; d = np.abs((x - x[i] + 2) % 4 - 2); beats.append(dict(tempo_bpm=float(A[i, 0]), first_beat_s=float(A[i, 1]), chance=round(c, 3))); left[(d < .33).mean(1) >= .7] = 0; left[i] = 0
        return dict(keys=[dict(key_pc=K.KEYS[i][0], mode=K.KEYS[i][1], chance=round(float(k[i]), 3)) for i in np.argsort(-k)], beats=beats, sure_key=bool(k.max() >= SURE_KEY))


def load(path: Path = FILE) -> Optional[Reader]:
    """The kept reader, or None when there is no model file."""
    if not path.is_file(): return None
    tag = f"{path}{path.stat().st_mtime_ns}"
    if tag not in _KEPT: _KEPT.clear(); _KEPT[tag] = Reader(torch.load(path, map_location="cpu", weights_only=True))
    return _KEPT[tag]
