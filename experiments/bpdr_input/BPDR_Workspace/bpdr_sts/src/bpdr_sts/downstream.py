"""Read-only downstream harmony evaluator (Melody -> Pasan -> Rahul) for BPDR-STS."""

import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .decomposition import SCALES, extract_f0_independent

REPO_ROOT = Path(__file__).resolve().parents[6]
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def extract_notes_from_audio(audio: np.ndarray, sr: int, min_note_s: float = 0.08) -> List[Dict[str, Any]]:
    """Segment an audio waveform into MIDI note events via independent F0 tracking."""
    t, f0, v, _ = extract_f0_independent(audio, sr, hop_s=0.01)
    if len(t) < 2:
        return []
    dt = float(np.median(np.diff(t)))
    midi_f = np.where(v, 69.0 + 12.0 * np.log2(np.where(v, f0, 440.0) / 440.0), np.nan)

    notes: List[Dict[str, Any]] = []
    i = 0
    n = len(t)
    while i < n:
        if not np.isfinite(midi_f[i]):
            i += 1
            continue
        cur_m = int(round(float(midi_f[i])))
        j = i + 1
        while j < n and np.isfinite(midi_f[j]) and abs(float(midi_f[j]) - cur_m) <= 0.65:
            j += 1
        dur = (j - i) * dt
        if dur >= min_note_s:
            notes.append({
                "pitch_midi": int(np.clip(int(round(float(np.median(midi_f[i:j])))), 24, 108)),
                "onset_s": round(float(t[i]), 4),
                "duration_s": round(float(dur), 4),
            })
        i = j
    return notes


def _infer_major_tonic(notes: List[Dict[str, Any]]) -> int:
    if not notes:
        return 0
    best_pc = 0
    best_score = -1.0
    for tonic in range(12):
        pcs = {(tonic + iv) % 12 for iv in SCALES["major"]}
        score = sum(n["duration_s"] for n in notes if (n["pitch_midi"] % 12) in pcs)
        if score > best_score:
            best_score = score
            best_pc = tonic
    return best_pc


def _label_to_pcs(label: str) -> List[int]:
    m = re.match(r"([A-G])([b#]?)", label)
    if not m:
        return []
    root = (PC[m.group(1)] + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)) % 12
    rest = label.split(":", 1)[1].lower() if ":" in label else label[len(m.group(0)) :].lower()
    if "dim" in rest or "hdim" in rest or "m7b5" in rest:
        iv = [0, 3, 6]
    elif "aug" in rest:
        iv = [0, 4, 8]
    elif rest.startswith("min") or (rest.startswith("m") and not rest.startswith("maj")):
        iv = [0, 3, 7]
    elif "sus" in rest:
        iv = [0, 5, 7]
    else:
        iv = [0, 4, 7]
    if "7" in rest and "maj7" not in rest:
        iv.append(10)
    elif "maj7" in rest:
        iv.append(11)
    return [(root + i) % 12 for i in iv]


def _tile_to_sixteen_bars(notes: List[Dict[str, Any]], bpm: float, meter: int = 4):
    bar_s = meter * 60.0 / bpm
    total = 16.0 * bar_s
    length = max(n["onset_s"] + n["duration_s"] for n in notes)
    period = max(bar_s, -(-length // bar_s) * bar_s)
    out = []
    k = 0
    while k * period < total:
        for n in notes:
            on = n["onset_s"] + k * period
            if on < total:
                out.append(dict(n, onset_s=on, duration_s=min(n["duration_s"], total - on)))
        k += 1
    return out, total


def evaluate_downstream_harmony(
    audio: np.ndarray,
    sr: int,
    bpm: float = 100.0,
    genre: str = "pop",
) -> Dict[str, Any]:
    """Run extracted notes through read-only Pasan + Rahul adapters and score chord-tone fit."""
    notes = extract_notes_from_audio(audio, sr)
    if not notes:
        return {"downstream_available": True, "n_notes": 0, "mean_note_duration_s": 0.0, "chord_tone_ratio": 0.0}

    mean_note_dur = float(np.mean([n["duration_s"] for n in notes]))
    tonic_pc = _infer_major_tonic(notes)

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from pp1_demo.adapters import pasan, rahul
        from pp1_demo.contracts import Settings, beat_grid

        tiled, total = _tile_to_sixteen_bars(notes, bpm)
        settings = Settings(tonic_pc=tonic_pc, bpm=bpm, genre=genre)
        beats = [dict(b, meter=4) for b in beat_grid(total, settings)]
        plan = pasan.predict(tiled, beats, settings)
        refined = rahul.predict(tiled, plan["chords"], settings)
        chords = refined["chords"]

        total_dur = 0.0
        in_chord_dur = 0.0
        for n in tiled:
            n_on, n_off = n["onset_s"], n["onset_s"] + n["duration_s"]
            n_pc = n["pitch_midi"] % 12
            for ch in chords:
                ov = min(n_off, ch["end_s"]) - max(n_on, ch["start_s"])
                if ov > 0:
                    total_dur += ov
                    if n_pc in _label_to_pcs(ch["label"]):
                        in_chord_dur += ov

        return {
            "downstream_available": True,
            "n_notes": len(notes),
            "mean_note_duration_s": round(mean_note_dur, 4),
            "inferred_tonic_pc": tonic_pc,
            "n_chords": len(chords),
            "chord_tone_ratio": round(in_chord_dur / max(total_dur, 1e-6), 4),
        }
    except Exception as exc:
        return {
            "downstream_available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "n_notes": len(notes),
            "mean_note_duration_s": round(mean_note_dur, 4),
            "inferred_tonic_pc": tonic_pc,
            "chord_tone_ratio": None,
        }
