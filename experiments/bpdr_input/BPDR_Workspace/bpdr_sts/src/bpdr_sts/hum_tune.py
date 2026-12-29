"""The user hums the tune they mean; we read it in three ways and sing the user's spoken words to each, so that they can pick.

close: the nearest notes to what was hummed, with the hummed timing.
clean: the most likely notes given the whole tune and its key, timing pulled towards the beat.
song:  only notes of the key, chord notes preferred on strong beats, fully on the beat.
Nothing is trained. The person decides which one is right: the program does not know what they meant.
"""

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .note_repair import decode_notes, frame_energy_db, note_centres, segment_notes, snap_notes
from .song_maker import MAJOR, MAX_SONG_S, MINOR, Q, _room, analyse_voice, band, clean_syllables, drop_quiet, sing

KINDS = ("close", "clean", "song")
TRIADS = {"major": [(0, "M"), (5, "M"), (7, "M"), (9, "m"), (2, "m")], "minor": [(0, "m"), (5, "m"), (7, "M"), (8, "M"), (3, "M"), (10, "M")]}


def _studio(name: str) -> Any:
    """beat_guess.py and octave.py live in the main Component 1 app; they only need numpy, so load the files directly."""
    p = Path(__file__).resolve().parents[3] / "source" / "bpdr_input" / "studio" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_c1_{name}", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


_beat, _octave = _studio("beat_guess"), _studio("octave")


class HumError(ValueError):
    """The hum cannot be used; the text is shown to the user."""


# ------------------------------------------------------------------ hum -> notes

def hum_notes(t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, energy_db: np.ndarray) -> List[Dict[str, float]]:
    """onset, offset and cents (above A440) of every hummed note."""
    v = np.asarray(voiced, bool) & np.isfinite(f0) & (np.asarray(f0) > 0)
    if v.sum() < 10:
        return []
    f = np.asarray(_octave.fix_octave_slips(dict(t=t, f0=f0, voiced=v))[0]["f0"], float); c = np.where(v, 1200 * np.log2(np.where(v, f, 440.0) / 440.0), np.nan)
    seg = segment_notes(t, c, v, energy_db)
    if not seg:
        return []
    dt = float(np.median(np.diff(t))); level = np.array([np.max(energy_db[i:j]) for i, j in seg]); loud = np.percentile(level, 75)
    out = [dict(on=float(t[i]), off=float(t[j - 1] + dt), cents=float(m), db=float(d)) for (i, j), m, d in zip(seg, note_centres(c, seg), level)]
    out = [n for n in out if n["db"] > loud - 22 and not (n["off"] - n["on"] < .12 and n["db"] < loud - 12)]; i = 0
    while i < len(out):                                                # a slide between two notes is not a note: give its time to the nearer pitch
        n = out[i]; near = [k for k in (i - 1, i + 1) if 0 <= k < len(out) and max(out[k]["on"] - n["off"], n["on"] - out[k]["off"]) < .04]
        if n["off"] - n["on"] < .11 and near:
            k = min(near, key=lambda q: abs(out[q]["cents"] - n["cents"])); out[k]["on"] = min(out[k]["on"], n["on"]); out[k]["off"] = max(out[k]["off"], n["off"]); out.pop(i)
        else:
            i += 1
    return out


KEY_DOUBT, BEAT_DOUBT = 6.0, .2                                        # how much better another key / beat must fit before we say the starting chord / click was not followed


def on_click(on: np.ndarray, dur: np.ndarray, bpm: float, first: float) -> Tuple[float, float, float]:
    """The person hums a little late and drifts a little. Tempo, first beat and fit (as in guess_beat) near the click they heard."""
    w = np.minimum(dur, 1.0) * (dur >= .06); w = w / max(w.sum(), 1e-9); best = (-9.0, bpm, first, 0.0)
    for b in bpm * np.arange(.94, 1.0601, .005):
        p = 60 / b; sh = np.arange(-.15, min(.45, .6 * p), .01); z = (on[None, :] - first - sh[:, None]) / p
        c = sum(a * (w * np.cos(2 * np.pi * k * z)).sum(1) for a, k in zip((.5, .3, .2), (1, 2, 4))); s = c - ((sh - .12) / .3) ** 2 * .3 - (np.log2(b / bpm) / .06) ** 2 * .05; j = int(s.argmax())
        if s[j] > best[0]: best = (float(s[j]), float(b), float(first + sh[j]), float(c[j]))
    return best[1:]


def read_hum(notes: Sequence[Dict[str, float]], key_hint: Optional[Tuple[int, str]] = None, guide: Optional[Dict[str, Any]] = None, beat_hint: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """Three readings of the same hum, sharing one key and one tempo. Each: list of dict(on, off, midi). key_hint fixes the key; beat_hint = (beats a minute, time of a first beat of a bar) fixes the beat; with a guide it is not used, because the count the person heard says more.
    guide = dict(key_pc, mode, tempo_bpm, first_beat_s): the chord and count the person heard before humming. It is used unless the hum clearly does not follow it."""
    if len(notes) < 3:
        raise HumError("We found fewer than three notes. Please hum the tune again with “da da da”, a little louder.")
    m = np.array([n["cents"] for n in notes]); on = np.array([n["on"] for n in notes]); off = np.array([n["off"] for n in notes]); dur = off - on
    if np.percentile(m, 95) - np.percentile(m, 5) < 120:
        raise HumError("We heard only one note. Please hum again and let the tune go up and down.")
    d = decode_notes(m, dur, onsets_s=on, key_hint=key_hint); followed = None
    if guide:
        p = {(k, q): v for k, q, v in d["keys_ranked"]}; mine = (int(guide["key_pc"]) % 12, guide["mode"]); gap = float(np.log(d["key_probability"] + 1e-30) - np.log(p.get(mine, 0.0) + 1e-30)); followed = dict(key=gap <= KEY_DOUBT, beat=True, key_gap=round(gap, 2), beat_gap=0.0)
        if followed["key"]: d = decode_notes(m, dur, onsets_s=on, key_hint=mine)
    key, mode = int(d["key_pc"]), d["key_mode"]; scale = MAJOR if mode == "major" else MINOR
    g = dict(tempo_bpm=float(beat_hint[0]), first_beat_s=float(beat_hint[1])) if beat_hint and not guide else _beat.guess_beat([dict(onset_s=a, duration_s=x) for a, x in zip(on, dur)])
    if guide:
        near = on_click(on, dur, float(guide["tempo_bpm"]), float(guide["first_beat_s"])); followed["beat_gap"] = round(g["fit"] - near[2], 3) if g else 0.0; followed["beat"] = followed["beat_gap"] <= BEAT_DOUBT
        if followed["beat"]: g = dict(tempo_bpm=near[0], first_beat_s=near[1])
    if g:
        bpm, first = g["tempo_bpm"], g["first_beat_s"]
    else:                                                              # too few notes: a usual note is one beat (or half, or two)
        bpm = 60 / float(np.median(np.diff(on))); first = float(on[0])
        while bpm > 140: bpm /= 2
        while bpm < 70: bpm *= 2
    beat = 60 / bpm; first -= 4 * beat * np.ceil(max(0.0, first - on[0] - (.4 if followed and followed["beat"] else .1) * beat) / (4 * beat)); b = (on - first) / beat; e = (off - first) / beat
    midi = {"close": 69 + snap_notes(m), "clean": 69 + d["semitones"]}

    def grid(step: float, pull: float) -> Tuple[np.ndarray, np.ndarray]:
        s = np.maximum(0, np.round(b / step)).astype(int)
        for i in range(1, len(s)):
            s[i] = max(s[i], s[i - 1] + 1)
        a = (1 - pull) * b + pull * s * step; z = a + np.maximum((1 - pull) * (e - b) + pull * np.maximum(1, np.round((e - b) / step)) * step, .2)
        for i in range(len(a) - 1):                                    # joined notes stay joined, and notes never overlap
            z[i] = a[i + 1] if a[i + 1] - z[i] < .3 * max(step, .5) or z[i] > a[i + 1] else z[i]
        return a, z

    times = {"close": grid(.25, 0.0), "clean": grid(.25, .7), "song": grid(.5, 1.0)}; a, z = times["song"]
    ch = pick_chords([dict(beat=p, beats=q - p, midi=int(k)) for p, q, k in zip(a, z, midi["clean"])], key, mode)
    want = (d["expected_cents"] / 100.0) + 69; cand = np.array([[k for k in range(int(round(w)) - 3, int(round(w)) + 4) if (k - key) % 12 in scale][:3 + 1] for w in want], dtype=object); song = []
    for i, w in enumerate(want):
        tones = [(key + ch[min(int(a[i] // 4), len(ch) - 1)][2] + q) % 12 for q in Q[ch[min(int(a[i] // 4), len(ch) - 1)][3]]]; strong = abs(a[i] % 2) < .01
        song.append(min(cand[i], key=lambda k: abs(k - w) - (.35 if strong and k % 12 in tones else 0)))
    midi["song"] = np.array([int(k) for k in song])
    out = {k: [dict(beat=float(p), beats=float(q - p), midi=int(n)) for p, q, n in zip(*times[k], midi[k])] for k in KINDS}
    return dict(versions=out, tempo_bpm=float(bpm), key_pc=key, mode=mode, key_probability=float(d["key_probability"]), keys_ranked=d["keys_ranked"], beat_guessed=bool(g), followed=followed)


def pick_chords(notes: Sequence[Dict[str, float]], key: int, mode: str) -> List[Tuple[float, float, int, str]]:
    """One simple chord a bar that holds most of the tune's notes; starts and ends at home when that fits."""
    bars = max(1, int(np.ceil(max(n["beat"] + n["beats"] for n in notes) / 4 - .02))); tri = TRIADS[mode]; fit = np.zeros((bars, len(tri)))
    for n in notes:
        for b in range(bars):
            w = min(n["beat"] + n["beats"], 4 * b + 4) - max(n["beat"], 4 * b)
            if w > 0:
                w *= 1.5 if n["beat"] % 2 < .2 else 1.0
                fit[b] += [w * ((n["midi"] - key - r) % 12 in Q[q]) for r, q in tri]
    fit /= np.maximum(fit.max(1, keepdims=True), 1e-6); fit += np.array([.1] + [0.0] * (len(tri) - 1)); fit[0, 0] += .2; fit[-1, 0] += .4
    best = fit[0]; back = np.zeros((bars, len(tri)), int); move = -.15 * np.eye(len(tri))
    for b in range(1, bars):
        s = best[:, None] + move; back[b] = s.argmax(0); best = s.max(0) + fit[b]
    path = [int(best.argmax())]
    for b in range(bars - 1, 0, -1):
        path.append(int(back[b][path[-1]]))
    return [(4.0 * b, 4.0, *tri[k]) for b, k in enumerate(reversed(path))]


# ------------------------------------------------------------------ words + notes

def fit_words(ends: Sequence[bool], notes: Sequence[Dict[str, float]], beat_s: float) -> List[Tuple[int, int, int, int]]:
    """Match syllables to notes in order. Returns (first syllable, how many, first note, how many): one of the two counts is always 1.
    Several notes on one syllable are cheapest for close, joined notes; several syllables share a long note. Pauses in the words and in the tune attract each other."""
    n, m = len(ends), len(notes); G = 6; INF = 1e9; best = np.full((n + 1, m + 1), INF); best[0, 0] = 0; back: Dict[Tuple[int, int], Tuple[int, int]] = {}
    gap = [(notes[j + 1]["beat"] - notes[j]["beat"] - notes[j]["beats"]) * beat_s for j in range(m - 1)] + [1.0]; dur = [k["beats"] * beat_s for k in notes]
    pause = [min(1.0, g / .3) if g > .1 else 0.0 for g in gap]
    join = [.45 + 1.2 * pause[j] + .04 * abs(notes[j + 1]["midi"] - notes[j]["midi"]) + .5 * min(dur[j], dur[j + 1]) for j in range(m - 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if best[i, j] >= INF:
                continue
            for s, k in [(1, 1)] + [(1, g) for g in range(2, G)] + [(g, 1) for g in range(2, G)]:
                if i + s > n or j + k > m:
                    continue
                c = sum(join[j:j + k - 1]) if k > 1 else 0.0
                if s > 1:
                    c += (s - 1) * .45 + s * 25 * max(0.0, .19 - dur[j] / s) + .8 * sum(ends[i:i + s - 1])
                c += .6 * abs(float(ends[i + s - 1]) - pause[j + k - 1]) + best[i, j]
                if c < best[i + s, j + k]:
                    best[i + s, j + k] = c; back[i + s, j + k] = (s, k)
    if best[n, m] >= INF:
        raise HumError("The words and the tune have very different lengths. Please hum the whole tune for these words.")
    out = []; i, j = n, m
    while i or j:
        s, k = back[i, j]; i -= s; j -= k; out.append((i, s, j, k))
    return out[::-1]


def lay_out(syl: Sequence[Dict[str, float]], notes: Sequence[Dict[str, float]], beat_s: float) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]], int, int]:
    """Repeat the tune (many words) or the words (long tune) when the counts are far apart, then match. Notes come back in beats."""
    n, m = len(syl), len(notes); length = 4 * float(np.ceil(max(k["beat"] + k["beats"] for k in notes) / 4 - .02)); room = max(1, int((MAX_SONG_S - 6 * beat_s) / (length * beat_s)))
    tunes = min(room, max(1, int(round(n / m)))) if n >= 1.7 * m else 1; words = max(1, int(round(m / n))) if m >= 1.7 * n else 1
    notes = [dict(k, beat=k["beat"] + r * length, src=i) for r in range(tunes) for i, k in enumerate(notes)]; syl = [dict(s, rep=r) for r in range(words) for s in syl][:5 * len(notes)]
    ends = [i + 1 == len(syl) or (syl[i + 1]["phrase"], syl[i + 1]["rep"]) != (s["phrase"], s["rep"]) for i, s in enumerate(syl)]; out: List[Dict[str, Any]] = []
    for i, s, j, k in fit_words(ends, notes, beat_s):
        a = notes[j]
        if s > 1:
            out += [dict(beat=a["beat"] + q * a["beats"] / s, beats=a["beats"] / s, midi=a["midi"], src=[a["src"]]) for q in range(s)]
        else:
            z = notes[j + k - 1]; out.append(dict(beat=a["beat"], beats=z["beat"] + z["beats"] - a["beat"], midi=a["midi"], steps=[(q["beat"], q["midi"]) for q in notes[j + 1:j + k]], src=[q["src"] for q in notes[j:j + k]]))
    return syl, out, tunes, words


def slow_down(syl: Sequence[Dict[str, float]], tune: Dict[str, Any]) -> float:
    """How much slower than hummed the song must be so that the words can be sung (1 to 1.6). The same for all versions."""
    beat = 60 / tune["tempo_bpm"]; short = np.percentile([k["beats"] * beat for k in lay_out(syl, tune["versions"]["clean"], beat)[1]], 20); return float(np.clip(.25 / short, 1.0, 1.6))


class Words:
    """The spoken words, analysed once and sung to as many tunes as needed."""

    def __init__(self, x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, spans: Sequence[Any], median_hz: float) -> None:
        self.x, self.sr, self.t, self.f0, self.voiced, self.median_hz = x, sr, np.asarray(t, float), np.asarray(f0, float), np.asarray(voiced, bool), float(median_hz)
        self.syl = clean_syllables(drop_quiet(spans, x, sr)) if len(spans) else []
        if len(self.syl) < 3:
            raise HumError("We found too few words. Please speak one or two full sentences.")
        self.voice = analyse_voice(x, sr, self.t, self.f0, self.voiced, self.syl)


def render(w: Words, tune: Dict[str, Any], kind: str, edits: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
    """Sing the words to one reading of the hum. edits: {note number: semitones up or down}, made by the user."""
    slow = slow_down(w.syl, tune); beat = 60 / tune["tempo_bpm"] * slow; notes = [dict(n, midi=n["midi"] + int((edits or {}).get(i, 0))) for i, n in enumerate(tune["versions"][kind])]
    every = [n["midi"] for v in tune["versions"].values() for n in v]; centre = 69 + 12 * np.log2(w.median_hz / 440) + (5 if w.median_hz < 150 else 3); up = 12 * int(round((centre - np.mean(every)) / 12))
    syl, sung, tunes, words = lay_out(w.syl, notes, beat); chords = pick_chords([dict(beat=k["beat"], beats=k["beats"], midi=k["midi"]) for k in sung], tune["key_pc"], tune["mode"]); total_beats = 4 * len(chords)
    lead = 0.0 if sung[0]["beat"] >= 2 else 4.0; offset = lead * beat; total = offset + total_beats * beat + 1.2; at = lambda b: round(offset + b * beat, 4)
    score = [dict(onset_s=at(k["beat"]), duration_s=round(k["beats"] * beat, 4), midi=k["midi"] + up, steps=[(at(b), q + up) for b, q in k.get("steps", ())], src=k["src"]) for k in sung]
    voice = _room(sing(w.x, w.sr, w.t, w.f0, w.voiced, syl, score, total, w.voice), w.sr); home = chords[0][2:]
    music = band(([(-4.0, 4.0, *home)] if lead else []) + chords + [(float(total_beats), 1.0, *chords[-1][2:])], 48 + tune["key_pc"], beat, offset, total, w.sr, tune["mode"] == "minor")
    rms = lambda y: float(np.sqrt(np.mean(np.square(y, dtype=np.float64)) + 1e-12)); voice = voice * (.11 / rms(voice)); song = voice + music * (.055 / rms(music))
    voice, song = (y * min(1.0, .93 / float(np.abs(y).max())) for y in (voice, song))
    return dict(voice=voice.astype(np.float32), song=song.astype(np.float32), score=dict(kind=kind, tempo_bpm=round(60 / beat, 2), slowed_by=round(slow, 2), metre=4, first_beat_s=round(offset, 4), tonic_pc=tune["key_pc"], mode=tune["mode"], bars=len(chords), notes=score,
                tune=[dict(beat=round(n["beat"], 3), beats=round(n["beats"], 3), midi=n["midi"] + up) for n in notes], chords=[dict(start_s=at(b), end_s=at(b + n), root_pc=(tune["key_pc"] + r) % 12, quality="min" if q == "m" else "maj") for b, n, r, q in chords],
                syllables=len(w.syl), hum_notes=len(notes), tune_repeats=tunes, word_repeats=words, edits={str(k): v for k, v in (edits or {}).items()}, source="hummed by the user; key, tempo and small corrections are estimates"))


def add_chords(x: np.ndarray, sr: int, notes: Sequence[Dict[str, float]], key_hint: Optional[Tuple[int, str]] = None, beat_hint: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """The person's own voice, not changed at all, with chords under it. Key and beat come from the hints, or from the rules when there are none."""
    r = read_hum(notes, key_hint=key_hint, beat_hint=beat_hint); song = r["versions"]["song"]; sec = 60 / r["tempo_bpm"]; first = notes[0]["on"] - r["versions"]["close"][0]["beat"] * sec; ch = pick_chords(song, r["key_pc"], r["mode"]); wait = max(0.0, -first); start = first + wait
    voice = np.concatenate([np.zeros(int(wait * sr)), np.asarray(x, float)]); total = max(len(voice) / sr, start + 4 * len(ch) * sec) + 1.0; voice = np.pad(voice, (0, max(0, int(total * sr) - len(voice))))[:int(total * sr)]
    music = band(ch, 48 + r["key_pc"], sec, start, total, sr, r["mode"] == "minor")[:len(voice)]; music = np.pad(music, (0, len(voice) - len(music))); on = np.abs(voice) > .02 * np.abs(voice).max(); rms = lambda y: float(np.sqrt(np.mean(np.square(y)) + 1e-12)); mix = voice * (.1 / rms(voice[on])) + music * (.05 / rms(music)); mix *= min(1.0, .93 / np.abs(mix).max())
    return dict(song=mix.astype(np.float32), key_pc=r["key_pc"], mode=r["mode"], tempo_bpm=round(r["tempo_bpm"], 1), notes=len(notes), chords=[dict(start_s=round(start + b * sec, 3), end_s=round(start + (b + n) * sec, 3), root_pc=(r["key_pc"] + k) % 12, quality="min" if q == "m" else "maj") for b, n, k, q in ch])


def same_tune(a: Sequence[Dict[str, float]], b: Sequence[Dict[str, float]]) -> bool:
    """Would two readings sound the same? Same notes, and starts within a tenth of a beat."""
    return all(p["midi"] == q["midi"] and abs(p["beat"] - q["beat"]) < .1 for p, q in zip(a, b))
