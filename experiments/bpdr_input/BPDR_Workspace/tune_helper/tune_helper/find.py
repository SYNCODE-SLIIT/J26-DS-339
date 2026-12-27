"""Finds the parts of a recording where no clear tune is heard. No song, score or question is needed.

For every second of voice fifteen plain numbers (steady notes, sliding, voiced time, change of mouth shape) give the odds of "no clear tune"; the odds are added up over
time, and a stretch is reported only when its sum is high enough. A logistic model, no deep network; the numbers are known from work on speech and song.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
try: from component1.engine import voice_kind as V
except ImportError: sys.path.append(str(Path(__file__).resolve().parents[2] / "component1")); from component1.engine import voice_kind as V
from component1.engine.decomposition import extract_f0_independent
from . import tunecheck as K
F = K.FRAME; W: Dict[str, Any] = json.loads(Path(__file__).with_name("find.json").read_text(encoding="utf-8"))

def odds(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """chance of "no clear tune" on an even grid (.5 where nobody sings), and the pitch line in cents"""
    x = np.asarray(x, float); t, f, v, tool = extract_f0_independent((x / max(1e-9, np.abs(x).max())).astype(np.float32), sr)
    if tool != "parselmouth": raise RuntimeError("the finder was trained with Parselmouth, which is not installed")
    g = np.arange(0, len(x) / sr, F); i = np.clip(np.searchsorted(t, g - .005), 0, len(t) - 1); f, v = np.asarray(f)[i], np.asarray(v, bool)[i]; c = K.cents(f, v); B = V.bands(x / max(1e-9, np.abs(x).max()), sr, g)
    n, h = int(W["window"] / F), int(W["step"] / F); q = np.full(len(np.arange(0, len(c) * F, W["step"])), .5)
    for a in range(0, max(1, len(c) - n + h), h):
        a = min(a, max(0, len(c) - n)); p, r = K.numbers(c[a:a + n]), V.measure(g[a:a + n], f[a:a + n], v[a:a + n], B[a:a + n])
        if p is not None and r is not None: q[min(len(q) - 1, max(0, round(((a + min(n, len(c)) / 2) * F - W["window"] / 2) / W["step"])))] = K.chance(np.r_[p, r][None], W)[0]
    return q, c

def pieces(P: np.ndarray) -> List[Tuple[int, int]]:
    d = W["step"]; e = np.clip((np.log(np.clip(P, 1e-4, 1 - 1e-4) / np.clip(1 - P, 1e-4, 1)) - W["off"]) * d, -4 * d, 4 * d); out = []
    def look(a: int, b: int) -> None:
        best, cur, st, r = -1., 0., a, None
        for i in range(a, b):
            if cur <= 0: cur, st = 0., i
            cur += e[i]
            if cur > best: best, r = cur, (st, i + 1)
        if r and best >= W["least"]: out.append(r); look(a, r[0]); look(r[1], b)
    look(0, len(e)); return sorted(out)

def raw_parts(x: np.ndarray, sr: int) -> Tuple[List[Tuple[float, float]], np.ndarray]:
    q, c = odds(x, sr); d, w = W["step"], W["window"]; return [(a * d + w / 2 - d / 2, (b - 1) * d + w / 2 + d / 2) for a, b in pieces(q)], c

def breath(c: np.ndarray, at: float, far: float = .5) -> float:
    """the nearest short pause within `far` seconds, or the same time"""
    m = [(a + b) / 2 * F for a, b in K.runs(~np.isfinite(c)) if b - a >= 6]; near = min(m, key=lambda q: abs(q - at), default=at); return near if abs(near - at) <= far else at

def unclear(x: np.ndarray, sr: int) -> Dict[str, Any]:
    """parts: [start, end] in seconds; share: how much of the voice is in them"""
    R, c = raw_parts(x, sr); end = len(x) / sr; P: List[List[float]] = []
    for a, b in R:
        a, b = (0. if a < .7 else breath(c, a)), (end if b > end - .7 else breath(c, b))
        if P and a - P[-1][1] < 1.: P[-1][1] = b
        elif b - a >= .8: P.append([a, b])
    v = np.isfinite(c); return dict(parts=[[round(a, 2), round(b, 2)] for a, b in P], share=round(float(sum(v[int(a / F):int(b / F)].sum() for a, b in P) / max(1, v.sum())), 2))
