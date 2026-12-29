"""Data for the Melody Evidence Model.

pairs: the same person reads and sings the same words (NUS-48E). Sounds (phones) are lined up, then pitch movement and sound length are moved from
read to sung separately: morph(pair, a, b), a = pitch step, b = length step, both 0 (read) to 1 (sung). Works on curves, not on audio.
"""
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

R = Path(__file__).resolve().parents[2]; NUS = R / "datasets/nus48e/nus-smc-corpus_48"; CACHE = R / "results/evidence/nus"; HOP = .02
GROUPS = (("ADIZ", "SAMF"), ("KENN", "MCUR"), ("MPUR", "ZHIY"), ("JLEE", "PMAR", "JTAN", "NJAT", "MPOL", "VKOW"))      # they share songs


def phones(p: Path) -> List[Tuple[float, float, str]]:
    return [(float(a), float(b), c.strip()) for a, b, c in (l.split(None, 2) for l in p.read_text().splitlines() if len(l.split()) >= 3)]


def curves(p: Path) -> Dict[str, np.ndarray]:
    """cents, voiced and loudness every 20 ms, cached."""
    q = CACHE / f"{p.parent.parent.name}_{p.parent.name}_{p.stem}.npz"
    if not q.is_file():
        import soundfile as sf
        from .decomposition import extract_f0_independent
        from .note_repair import frame_energy_db
        x, sr = sf.read(p, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); n = 30 * sr; T, C, V, E = [], [], [], []
        for i in range(0, len(x), n):
            y = x[i:i + n]
            if len(y) < sr: break
            t, f, v = extract_f0_independent(y, sr)[:3]; v = np.asarray(v, bool) & (f > 0); T.append(t + i / sr); C.append(np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)); V.append(v); E.append(frame_energy_db(y, sr, t))
        t, c, v, e = map(np.concatenate, (T, C, V, E)); g = np.arange(0, t[-1], HOP); k = np.clip(np.searchsorted(t, g), 0, len(t) - 1); CACHE.mkdir(parents=True, exist_ok=True); np.savez(q, c=c[k], v=v[k], e=e[k])
    z = np.load(q); return dict(c=z["c"], v=z["v"].astype(bool), e=z["e"])


def lined_up(who: str, song: str) -> List[Tuple[Tuple[float, float], Tuple[float, float], str]]:
    a, b = (phones(NUS / who / k / f"{song}.txt") for k in ("read", "sing")); a, b = ([p for p in q if p[2] not in ("sil", "sp")] for q in (a, b))
    return [((a[i + k][0], a[i + k][1]), (b[j + k][0], b[j + k][1]), a[i + k][2]) for i, j, n in SequenceMatcher(None, [p[2] for p in a], [p[2] for p in b], autojunk=False).get_matching_blocks() for k in range(n)]


def morph(A: Dict[str, np.ndarray], B: Dict[str, np.ndarray], P: List[Any], a: float, b: float) -> Dict[str, np.ndarray]:
    """Curves for the sounds P, with pitch a of the way and length b of the way from read (A) to sung (B). a=b=0 and a=b=1 go through the same resampling."""
    for q in (A, B):
        if "mid" not in q: q["mid"] = np.nanmedian(q["c"]); q["loud"] = np.percentile(q["e"], 95)
    ma, mb, la, lb = A["mid"], B["mid"], A["loud"], B["loud"]; out: Dict[str, List[np.ndarray]] = dict(c=[], v=[], e=[])
    for (s0, s1), (u0, u1), _ in P:
        n = max(1, int(round(np.exp((1 - b) * np.log(max(s1 - s0, HOP)) + b * np.log(max(u1 - u0, HOP))) / HOP))); w = (np.arange(n) + .5) / n; got = []
        for q, x0, x1, m, l in ((A, s0, s1, ma, la), (B, u0, u1, mb, lb)):
            k = np.clip(((x0 + w * (x1 - x0)) / HOP).astype(int), 0, len(q["c"]) - 1); r = np.arange(max(0, int(x0 / HOP)), min(len(q["c"]), int(x1 / HOP) + 1)); ok = r[q["v"][r]]
            got.append((np.interp((x0 + w * (x1 - x0)) / HOP, ok, q["c"][ok]) - m if len(ok) else np.full(n, np.nan), q["v"][k], q["e"][k] - l))
        (c0, v0, e0), (c1, v1, e1) = got; none0, none1 = np.isnan(c0[0]), np.isnan(c1[0]); c = c1 if none0 else c0 if none1 else (1 - a) * c0 + a * c1; v = (v0 | v1) & ~np.isnan(c); out["c"].append(np.where(v, c, np.nan)); out["v"].append(v); out["e"].append((e0 + e1) / 2)
    return {k: np.concatenate(v) for k, v in out.items()}
