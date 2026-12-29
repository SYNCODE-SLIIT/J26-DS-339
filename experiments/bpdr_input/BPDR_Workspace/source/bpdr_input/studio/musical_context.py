"""Musical setting of a take: key, tempo, metre, first beat, bars and genre, each with its source and how sure we are.

Component 1 owns the moment of recording, so it can CAPTURE these (home chord and count-in), ESTIMATE the key when it was not
captured, and ASK one question when unsure. The melody and chord components still own the final notes, key, beats and chords.
Rule: an unknown value stays ``None`` with source ``unknown``. It is never replaced by C major or 120 BPM.
The chord models work in the relative major, so keys are compared as 12 classes (A minor and C major are the same class).
"""
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# How often each scale degree is used in melodies (Temperley's key profiles).
PROFILES = {
    "major": np.array([.748, .060, .488, .082, .670, .460, .096, .715, .104, .366, .057, .400]),
    "minor": np.array([.712, .084, .474, .618, .049, .460, .105, .747, .404, .067, .133, .330]),
}
_LP = np.stack([np.log(np.roll(PROFILES[m] / PROFILES[m].sum(), k)) for m in ("major", "minor") for k in range(12)])   # 24 x 12
KEY_EVIDENCE_WEIGHT = 2.0      # how strongly each second of singing counts; chosen on development singers (tools/fit_key_confidence_dev.py clear)
ASK_BELOW = 0.80               # ask when the best key class is less likely than this
SOURCES = ("captured", "user", "estimated", "unknown")
MIN_BARS = 2


def relative_major(tonic_pc: int, mode: str) -> int:
    return (int(tonic_pc) + (3 if mode == "minor" else 0)) % 12


def pitch_class_seconds(notes: Sequence[Dict[str, Any]]) -> np.ndarray:
    h = np.zeros(12)
    for n in notes:
        h[int(round(n["pitch_midi"])) % 12] += min(float(n["duration_s"]), 1.0)       # one long note must not decide the key alone
    return h


def key_posterior(pc_seconds: np.ndarray, weight: Optional[float] = None) -> Dict[str, Any]:
    """Probability of each key class, plus the more likely mode inside the best class."""
    h = np.asarray(pc_seconds, float)
    if h.sum() <= 0:
        return {"probabilities": [round(1 / 12, 4)] * 12, "best_class": None, "second_class": None, "confidence": 0.0, "tonic_pc": None, "mode": None}
    s = (KEY_EVIDENCE_WEIGHT if weight is None else weight) * (_LP @ h)
    p = np.exp(s - s.max()); p /= p.sum()
    cls = np.array([p[k] + p[12 + (k - 3) % 12] for k in range(12)])
    order = np.argsort(-cls, kind="stable"); b = int(order[0])
    mode = "major" if p[b] >= p[12 + (b - 3) % 12] else "minor"
    return {"probabilities": [round(float(v), 4) for v in cls], "best_class": b, "second_class": int(order[1]), "confidence": round(float(cls[b]), 4),
            "tonic_pc": b if mode == "major" else (b - 3) % 12, "mode": mode}


# ---------------------------------------------------------------- the package fields

def _field(value: Any, source: str, confidence: Optional[float] = None) -> Dict[str, Any]:
    assert source in SOURCES
    return {"value": value, "source": source if value is not None else "unknown", "confidence": confidence if value is not None else None}


def parse_capture(raw: Any) -> Dict[str, Any]:
    """Validate what the page captured. Every item is optional; a bad value is an error, never a silent default."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - {"tonic_pc", "mode", "tempo_bpm", "metre", "first_beat_s", "genre"}:
        raise ValueError("'capture' has an unknown field.")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
    out: Dict[str, Any] = {k: v for k, v in raw.items() if v is not None}
    if ("tonic_pc" in out) != ("mode" in out):
        raise ValueError("'tonic_pc' and 'mode' must be given together.")
    if "tonic_pc" in out and (isinstance(out["tonic_pc"], bool) or out["tonic_pc"] not in range(12) or out["mode"] not in ("major", "minor")):
        raise ValueError("'tonic_pc' must be 0 to 11 and 'mode' must be major or minor.")
    if "tempo_bpm" in out and not (num(out["tempo_bpm"]) and 40 <= out["tempo_bpm"] <= 240):
        raise ValueError("'tempo_bpm' must be between 40 and 240.")
    if "metre" in out and (isinstance(out["metre"], bool) or out["metre"] != 4):
        raise ValueError("Only 4 beats in a bar is supported.")
    if "first_beat_s" in out and not (num(out["first_beat_s"]) and -60 <= out["first_beat_s"] <= 600):
        raise ValueError("'first_beat_s' must be a time in seconds.")
    if "genre" in out and out["genre"] not in GENRES:
        raise ValueError(f"'genre' must be one of {', '.join(GENRES)}.")
    return out


GENRES = ("pop", "rock", "folk", "country", "soul", "jazz", "electronic")


def bar_layout(notes: Sequence[Dict[str, Any]], tempo_bpm: float, first_beat_s: float, metre: int = 4) -> Dict[str, Any]:
    """First bar line at or before the tune, and how many bars the tune fills.

    A pickup longer than half a beat gets its own bar in front, so it is never lost. Trimming can put the counted first beat before time
    zero; moving by whole bars keeps the bar lines right.
    """
    beat = 60.0 / tempo_bpm; bar = metre * beat
    start = min(n["onset_s"] for n in notes); end = max(n["onset_s"] + n["duration_s"] for n in notes)
    line = first_beat_s + np.floor((start + 0.5 * beat - first_beat_s) / bar) * bar
    return {"bar_line_s": float(line), "bar_s": bar, "bars": max(1, int(np.ceil((end - 0.25 * beat - line) / bar)))}      # a slightly late release adds no bar


def build(notes: Sequence[Dict[str, Any]], capture: Dict[str, Any], offset_s: float = 0.0) -> Dict[str, Any]:
    """Combine what was captured with what can be estimated. ``offset_s`` is how much was cut from the start of the recording."""
    g = key_posterior(pitch_class_seconds(notes)); c = capture
    sure = g["best_class"] is not None and g["confidence"] >= ASK_BELOW
    if "tonic_pc" in c:
        cap = {"tonic_pc": c["tonic_pc"], "mode": c["mode"]}; ck = relative_major(**cap); conflict = bool(sure and g["best_class"] != ck)
        tonic, mode = _field(cap["tonic_pc"], "captured"), _field(cap["mode"], "captured")
        other = {"tonic_pc": g["best_class"], "mode": "major"} if g["best_class"] not in (None, ck) else {"tonic_pc": g["second_class"], "mode": "major"} if g["second_class"] is not None else None
        cands, reason = [cap] + ([other] if other else []), "conflict" if conflict else None
    else:
        tonic, mode = _field(g["tonic_pc"], "estimated", g["confidence"]), _field(g["mode"], "estimated", g["confidence"])
        cands = [] if g["best_class"] is None else [{"tonic_pc": g["tonic_pc"], "mode": g["mode"]}, {"tonic_pc": g["second_class"], "mode": "major"}]
        reason = "unsure" if cands and not sure else None
    first = None if "first_beat_s" not in c else round(float(c["first_beat_s"]) - offset_s, 4)
    ctx = {"tonic_pc": tonic, "mode": mode, "tempo_bpm": _field(c.get("tempo_bpm"), "captured"), "metre": _field(c.get("metre"), "captured"),
           "first_beat_s": _field(first, "captured"), "genre": _field(c.get("genre"), "user"), "bars_available": _field(None, "unknown"),
           "key_candidates": cands, "key_question": {"needed": reason is not None, "reason": reason, "answered": None},
           "key_estimate": {k: g[k] for k in ("tonic_pc", "mode", "confidence", "probabilities")},
           "time_reference": "seconds from the start of accepted.wav", "confidence_note": "Model score, not a measured chance of being right."}
    return refresh_bars(ctx, notes)


def refresh_bars(ctx: Dict[str, Any], notes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    t, f = ctx["tempo_bpm"], ctx["first_beat_s"]
    if notes and t["value"] is not None and f["value"] is not None:
        ctx["bars_available"] = _field(bar_layout(notes, t["value"], f["value"], ctx["metre"]["value"] or 4)["bars"], "estimated")
    return ctx


def answer_key(ctx: Dict[str, Any], choice: str) -> Dict[str, Any]:
    """'skip' keeps the current value and its source; nothing is invented."""
    if choice not in ("optA", "optB", "skip") or len(ctx["key_candidates"]) < 2:
        raise ValueError("That is not one of the choices.")
    ctx["key_question"]["answered"] = choice
    if choice != "skip":
        k = ctx["key_candidates"][0 if choice == "optA" else 1]
        ctx["tonic_pc"], ctx["mode"] = _field(k["tonic_pc"], "user"), _field(k["mode"], "user")
    return ctx


def missing_for_chords(ctx: Dict[str, Any]) -> List[str]:
    return [k for k in ("tonic_pc", "mode", "tempo_bpm", "first_beat_s") if ctx[k]["value"] is None]


def beats_from_taps(taps_s: Any) -> Dict[str, float]:
    """Tempo and first beat from taps on every beat, the first tap on beat 1. A straight line through all taps averages out shaky ones."""
    if not isinstance(taps_s, list) or not 8 <= len(taps_s) <= 128 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in taps_s):
        raise ValueError("Tap at least 8 beats.")
    t = np.asarray(taps_s, float); i = np.arange(len(t)); step, first = np.polyfit(i, t, 1); err = np.abs(t - (first + step * i))
    if step <= 0 or not 40 <= 60 / step <= 240 or np.any(np.diff(t) <= 0) or err.max() > 0.35 * step:
        raise ValueError("The taps were not even enough. Tap once on every beat, without a gap.")
    return {"tempo_bpm": round(float(60 / step), 2), "first_beat_s": round(float(first), 4)}
