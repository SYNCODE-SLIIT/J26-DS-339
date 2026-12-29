"""True notes for whole HumTrans recordings: start and end times from the published corrected labels (Dynamic HumTrans, filtered_train), pitch from the score.
Only recordings where the number of times equals the number of score notes. Singers, dev and test songs keep their roles."""
import io, zipfile
from functools import lru_cache
from pathlib import Path
import mido, numpy as np
W = Path(__file__).resolve().parents[2]; D = W / "datasets"; Z = D / "humtrans_labels_gupta/heurestic_filtered_onsets_offsets/filtered_train.zip"

@lru_cache(None)
def _zips():
    a, b = zipfile.ZipFile(Z), zipfile.ZipFile(D / "humtrans/all_midi.zip"); return a, {Path(n).name.replace("_onsets_offsets.txt", ""): n for n in a.namelist() if n.endswith(".txt")}, b, {Path(n).stem: n for n in b.namelist() if n.endswith(".mid")}

def steady(k):
    """True when the published times follow the score at one steady speed (spread under a quarter of a beat). In the others the times sit on the wrong notes:
    big jumps, and only 57% of hummed notes agree in pitch, against 93%. Uses the labels only, never our model."""
    T = truth(k); on = np.array([a for a, _, _ in score(k)])
    if T is None or not (np.diff(T[:, 0]) > 0).all(): return False
    m = mido.MidiFile(file=io.BytesIO(_zips()[2].read(_zips()[3][k]))); bpm = next((6e7 / x.tempo for t in m.tracks for x in t if x.type == "set_tempo"), 120.0); y = on * bpm / 60; a, b = np.polyfit(T[:, 0], y, 1); return bool(np.std(y - a * T[:, 0] - b) <= .25)


def names(): return set(_zips()[1])
def audio(k): return next((p for p in (D / f"humtrans_r{i}/audio/{k}.wav" for i in (1, 2)) if p.is_file()), None)

def score(k):
    t, on, out = 0., {}, []
    for m in mido.MidiFile(file=io.BytesIO(_zips()[2].read(_zips()[3][k]))):
        t += m.time
        if m.type == "note_on" and m.velocity > 0: on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on: s = on.pop(m.note); out.append((s, t, m.note))
    return sorted(out)

def truth(k):
    """notes x (start s, end s, midi number in the score), or None"""
    if k not in _zips()[1]: return None
    q = np.array([[float(x) for x in l.replace(",", " ").split()[:2]] for l in _zips()[0].read(_zips()[1][k]).decode().splitlines() if l.strip()]); s = score(k)
    if len(q) != len(s) or len(q) < 4: return None
    return np.c_[q / (44100 if q.max() > 100 else 1), [n for _, _, n in s]]
