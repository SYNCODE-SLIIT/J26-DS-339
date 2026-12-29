"""SWITCHED OFF: did not pass its test on 28 December 2026 (see PLAN.md, "2.4").
Listening in a noisy room, for the inside models only: nothing made here is ever handed on.
The usual pitch line takes a ringing clock or a vacuum cleaner for a voice. SwiftF0 (a pitch tool by others, MIT) does so less often. Where the two disagree a lot, the models get
a strongly cleaned copy and SwiftF0's pitch line. Where they agree, nothing changes: the very same numbers go on."""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, List, Tuple
import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening

NOISY = .10                             # from this share of disagreement on; practice: clean hums at most .06, vacuum cleaner and clock at least .12
VOICE, SHORT = .5, .06                  # SwiftF0's own limit for a voice; shorter moments are dropped (seconds)
_TOOL: List[Any] = []

def swift(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _TOOL:
        try: import swift_f0
        except ImportError: sys.path.append(str(Path(__file__).resolve().parents[3] / "readers/swift_f0")); import swift_f0
        _TOOL.append(swift_f0.SwiftF0(threads=1))
    r = _TOOL[0].detect((x * (.5 / max(float(np.abs(x).max()), 1e-6))).astype(np.float32), sr, 60, 1100); return np.asarray(r.timestamps), np.asarray(r.pitch_hz), np.asarray(r.confidence)
def disagree(t: np.ndarray, f: np.ndarray, v: np.ndarray, S: Any) -> float:
    """share of the voice moments of the usual line where SwiftF0 hears none, or another pitch (2 semitones)"""
    st, p, c = S; f = np.nan_to_num(np.asarray(f, float)); v = np.asarray(v, bool) & (f > 0)
    if not v.any(): return 1.
    i = np.clip(np.searchsorted(st, t), 0, len(st) - 1); return float((~binary_dilation(c >= VOICE, iterations=2)[i] | (np.abs(12 * np.log2(np.where(v, f, 1) / p[i])) > 2))[v].mean())
def listen_again(x: np.ndarray, sr: int, S: Any, before: Any, pitch: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """sound, times, pitch, voice for the models. `before` and `pitch` are the usual first steps"""
    from ..clean import clean
    z = before(clean(x, strong=True)[0].astype(np.float32), sr); t = pitch(z, sr)[0]; st, p, c = S; v = binary_closing(np.pad(c >= VOICE, 9), np.ones(3))[9:-9]; v = binary_opening(v, np.ones(max(1, round(SHORT / (st[1] - st[0]))))); i = np.clip(np.searchsorted(st, t), 0, len(st) - 1); return z, t, np.where(v[i], p[i], np.nan), v[i]
