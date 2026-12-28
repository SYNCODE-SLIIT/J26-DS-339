"""Convert each dataset to one song format.

song = dict(id, artist, title, genres, tags, meter[T], pos[T], bar[T], chord_abs[T] (root*7+fam, -1 unknown, -2 no chord),
            occ[T], notes[N,3] (onset_beat, offset_beat, midi), src[N] (0 vocal, 1 fill), stats)
"""
import json
import pickle
import re

import numpy as np

from .config import DATA, GENRES, HOOKTHEORY, OLD_WINDOWS, ROOT, TRACKS
from .harmony import intervals_to_family, parse_label


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", re.sub(r"\(.*?\)|\[.*?\]", "", s.lower().replace("&", "and")))


def to_beats(t, bt):
    """Seconds -> fractional beat index, extrapolating with the edge tempo."""
    t = np.asarray(t, float)
    i = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 2)
    return i + (t - bt[i]) / (bt[i + 1] - bt[i])


def label_beats(starts, ends, codes, T):
    """Dominant chord per beat. Ties go to the chord already sounding, so mid-beat pushes land on the next beat."""
    occ = {}
    for s, e, c in zip(starts, ends, codes):
        for b in range(max(0, int(np.floor(s))), min(T, int(np.ceil(e)))):
            w = min(e, b + 1) - max(s, b)
            if w > 0:
                d = occ.setdefault(b, {})
                d[c] = d.get(c, 0) + w
    lab, conf = np.full(T, -1), np.zeros(T, np.float32)
    for b, d in occ.items():
        top = max(d.values())
        lab[b] = next(c for c, w in d.items() if w >= top - 0.08)
        conf[b] = top
    return lab, conf


def read_track(path):
    try:
        L = lambda n: json.loads((path / n).read_text())
        meta, beats, chords = L("meta.json"), L("beats.json"), L("chords.json")
        voc, comb = L("vocal_melody.json"), L("combined_melody.json")
    except (OSError, ValueError):
        return None
    B = beats["beats"]
    if len(B) < 32:
        return None
    bt = np.array([b["time_sec"] for b in B])
    if np.any(np.diff(bt) <= 0):
        return None
    ev = chords["events"]
    codes = []
    for e in ev:
        p = parse_label(e["raw_label"])
        codes.append(-2 if e["raw_label"] == "N" else -1 if p is None else p[0] * 7 + p[1])
    s, e = to_beats([x["start_sec"] for x in ev], bt), to_beats([x["end_sec"] for x in ev], bt)
    lab, occ = label_beats(s, e, codes, len(B))

    # Recordings tuned off A440 round to the wrong semitone; remove the accompaniment's offset before rounding.
    cents = meta["qc_metrics"].get("instr_tuning_offset_cents") or 0.0
    cents = cents if abs(cents) >= 8 else 0.0

    def notes(m, source=None):
        r = [(n["onset_sec"], n["offset_sec"], np.floor(n["midi_pitch"] - cents / 100 + 0.5)) for n in m["notes"]
             if source is None or n["source"] == source]
        a = np.array(r, float).reshape(-1, 3)
        if len(a):
            a[:, 0], a[:, 1] = to_beats(a[:, 0], bt), to_beats(a[:, 1], bt)
        return a

    v, f = notes(voc), notes(comb, "instr_fill")
    frac = np.abs(s - np.round(s))
    q = meta["qc_metrics"]
    return dict(
        id=meta["video_id"], artist=meta["primary_artist"], title=meta["title"], primary_genre=meta["primary_genre"],
        genres=[GENRES.index(g) for g in meta["all_genres"].split("; ") if g in GENRES],
        tags=meta["qc_tags"], meter=np.array([b["meter_numerator"] for b in B]),
        pos=np.array([b["beat_in_bar"] - 1 for b in B]), bar=np.array([b["bar_index"] for b in B]),
        chord_abs=lab, occ=occ, notes=np.vstack([v, f]), src=np.r_[np.zeros(len(v)), np.ones(len(f))].astype(int),
        stats=dict(q, bpm=beats["median_bpm"], beat_prob=beats["mean_beat_prob"], duration=meta["duration_sec"],
                   onbeat=float(np.mean(frac < 0.15)), ss_key=meta["sheetsage_key_hint"]))


def freeze(force=False):
    """Snapshot of finished songs. Delete snapshot_ids.json and pass force=True to take a newer one."""
    out = DATA / "new_songs.pkl"
    if out.exists() and not force:
        return pickle.loads(out.read_bytes())
    ids_file = ROOT / "snapshot_ids.json"
    ids = json.loads(ids_file.read_text()) if ids_file.exists() else sorted(p.name for p in TRACKS.iterdir() if p.is_dir())
    songs = [s for s in (read_track(TRACKS / i) for i in ids) if s]
    ids_file.write_text(json.dumps([s["id"] for s in songs], indent=0))
    out.write_bytes(pickle.dumps(songs))
    return songs


SCALE_TO_MAJOR = {(2, 2, 1, 2, 2, 2): 0, (2, 1, 2, 2, 1, 2): 3, (2, 2, 1, 2, 2, 1): 5, (2, 1, 2, 2, 2, 1): 10,
                  (1, 2, 2, 2, 1, 2): 8, (2, 2, 2, 1, 2, 2): 7, (1, 2, 2, 1, 2, 2): 1, (2, 1, 2, 2, 1, 3): 3}


def load_hooktheory():
    """Human annotations; single key and single 3/4 or 4/4 metre only."""
    songs = []
    for k, x in json.loads(HOOKTHEORY.read_text()).items():
        a = x["annotations"]
        if not a.get("melody") or not a.get("harmony") or len(a["keys"]) != 1 or len(a["meters"]) != 1:
            continue
        m, sc = a["meters"][0]["beats_per_bar"], tuple(a["keys"][0]["scale_degree_intervals"])
        T = int(np.ceil(a["num_beats"]))
        if m not in (3, 4) or sc not in SCALE_TO_MAJOR or T < 4 * m:
            continue
        H = a["harmony"]
        fam = [intervals_to_family(h["root_position_intervals"]) for h in H]
        lab, occ = label_beats([h["onset"] for h in H], [h["offset"] for h in H],
                               [-1 if f is None else (h["root_pitch_class"] % 12) * 7 + f for h, f in zip(H, fam)], T)
        n = np.array([(z["onset"], z["offset"], 60 + 12 * z["octave"] + z["pitch_class"]) for z in a["melody"]], float)
        songs.append(dict(
            id=k, artist=x["hooktheory"]["artist"], title=x["hooktheory"]["song"], split=x["split"], genres=[], tags=[],
            meter=np.full(T, m), pos=np.arange(T) % m, bar=np.arange(T) // m, chord_abs=lab, occ=occ,
            notes=n, src=np.zeros(len(n), int),
            key=np.full(T, (a["keys"][0]["tonic_pitch_class"] + SCALE_TO_MAJOR[sc]) % 12)))
    return songs


def load_old():
    """Phase 3 V2 windows (train + val; its test split stays locked). Already in the relative-major frame."""
    out = []
    with OLD_WINDOWS.open() as f:
        for line in f:
            x = json.loads(line)
            if x["split"] == "test":
                continue
            g = x["beat_grid"]
            bt = np.array([b["time_sec"] for b in g] + [g[-1]["time_sec"] + g[-1]["duration_sec"]])
            n = np.array([(m["onset_sec"], m["onset_sec"] + m["duration_sec"], m["midi_pitch"]) for m in x["melody"]], float)
            n[:, 0], n[:, 1] = to_beats(n[:, 0], bt), to_beats(n[:, 1], bt)
            lab = np.array([t["root_id"] * 7 + t["family_id"] if t["model_target_mask"] else -1 for t in x["beat_targets"]])
            out.append(dict(id=x["track_id"], artist=x["artist_id"], split=x["split"], genres=[], tags=[],
                            meter=np.array([b["meter_numerator"] for b in g]), pos=np.array([b["beat_in_bar"] - 1 for b in g]),
                            bar=np.array([b["bar_index"] for b in g]), chord_abs=lab, occ=np.ones(len(g), np.float32),
                            notes=n, src=np.zeros(len(n), int), key=np.zeros(len(g), int)))
    return out
