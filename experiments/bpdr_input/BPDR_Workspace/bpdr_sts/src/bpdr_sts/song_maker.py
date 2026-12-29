"""Turn speech into a song: each spoken syllable is sung on one note of a tune, on the beat, with music.

Nothing is trained and no tune is predicted from the speech. The tune is either a well-known one the user picks (all out of copyright) or a new
one written by simple rules for the number of syllables spoken. The words and the voice are the user's own (WORLD analysis and synthesis).
Because the tune is chosen, its notes, key, tempo and beats are known exactly and can be handed to the next components without guessing.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.signal import fftconvolve

from .vocoder import _highpass_filter

FRAME_S = 0.005
MAX_SONG_S = 45.0
MAJOR, MINOR = [0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10]
Q = {"M": (0, 4, 7), "m": (0, 3, 7)}


def _t(s: str) -> List[Tuple[int, float]]:
    """'0 0 7:2' -> [(0, 1 beat), (0, 1 beat), (7, 2 beats)]; numbers are semitones above the home note."""
    return [(int(a.split(":")[0]), float(a.split(":")[1]) if ":" in a else 1.0) for a in s.split()]


_TW_A, _TW_B = "0 0 7 7 9 9 7:2 5 5 4 4 2 2 0:2 ", "7 7 5 5 4 4 2:2 "
KNOWN = {
    "twinkle": dict(title="Twinkle, Twinkle, Little Star", notes=_t(_TW_A + _TW_B * 2 + _TW_A), chords=[(0, "M"), (0, "M"), (5, "M"), (0, "M"), (5, "M"), (0, "M"), (7, "M"), (0, "M")]
                    + [(0, "M"), (5, "M"), (0, "M"), (7, "M")] * 2 + [(0, "M"), (0, "M"), (5, "M"), (0, "M"), (5, "M"), (0, "M"), (7, "M"), (0, "M")]),
    "ode": dict(title="Ode to Joy", notes=_t("4 4 5 7 7 5 4 2 0 0 2 4 4:1.5 2:.5 2:2 4 4 5 7 7 5 4 2 0 0 2 4 2:1.5 0:.5 0:2"),
                chords=[(0, "M"), (0, "M"), (7, "M"), (7, "M"), (0, "M"), (0, "M"), (0, "M"), (7, "M"), (0, "M"), (0, "M"), (7, "M"), (7, "M"), (0, "M"), (0, "M"), (7, "M"), (0, "M")]),
    "frere": dict(title="Frère Jacques", notes=_t("0 2 4 0 0 2 4 0 4 5 7:2 4 5 7:2 7:.5 9:.5 7:.5 5:.5 4 0 7:.5 9:.5 7:.5 5:.5 4 0 0 -5 0:2 0 -5 0:2"), chords=[(0, "M")] * 16),
}
NEW = {"new_bright": dict(title="A new bright tune", scale=MAJOR, prog=[(0, "M"), (7, "M"), (9, "m"), (5, "M")], minor=False),
       "new_sad": dict(title="A new sad tune", scale=MINOR, prog=[(0, "m"), (8, "M"), (3, "M"), (10, "M")], minor=True)}
STYLES = {**{k: v["title"] for k, v in NEW.items()}, **{k: v["title"] for k, v in KNOWN.items()}}


# ------------------------------------------------------------------ syllables

def clean_syllables(spans: Sequence[Any], min_s: float = 0.09) -> List[Dict[str, float]]:
    """Join scraps that are too short to sing onto a neighbour, and number the spoken phrases (a pause starts a new one)."""
    out: List[Dict[str, float]] = []
    for s in spans:
        d = dict(on=float(s.onset_s), off=float(s.offset_s), v0=float(s.vowel_core_start_s), v1=float(s.vowel_core_end_s))
        if out and d["off"] - d["on"] < min_s and d["on"] - out[-1]["off"] < 0.06:
            out[-1]["off"] = d["off"]
        elif out and out[-1]["off"] - out[-1]["on"] < min_s and d["on"] - out[-1]["off"] < 0.06:
            d["on"] = out[-1]["on"]; out[-1] = d
        else:
            out.append(d)
    ph = 0
    for i, d in enumerate(out):
        if i and d["on"] - out[i - 1]["off"] > 0.30:
            ph += 1
        d["phrase"] = ph
        if d["v1"] - d["v0"] < 0.04:                                   # no clear vowel found: use the middle of the syllable
            m, h = (d["on"] + d["off"]) / 2, max(0.02, 0.3 * (d["off"] - d["on"])); d["v0"], d["v1"] = m - h, m + h
    return out


def drop_quiet(spans: Sequence[Any], x: np.ndarray, sr: int, below_db: float = 26.0) -> List[Any]:
    """Leave out breaths and room noise: sounds far quieter than the speaker's normal syllables."""
    db = [10 * np.log10(np.mean(np.square(x[int(s.onset_s * sr):max(int(s.offset_s * sr), int(s.onset_s * sr) + 32)], dtype=np.float64)) + 1e-12) for s in spans]
    usual = np.percentile(db, 75); keep = []
    for i, (s, d) in enumerate(zip(spans, db)):
        alone = (i == 0 or s.onset_s - spans[i - 1].offset_s > .3) and (i + 1 == len(spans) or spans[i + 1].onset_s - s.offset_s > .3)
        if d > usual - below_db and not (alone and s.offset_s - s.onset_s < .15 and d < usual - 12):      # a short, soft sound on its own is a click or breath
            keep.append(s)
    return keep


def phrase_sizes(syl: Sequence[Dict[str, float]], longest: int = 10) -> List[int]:
    sizes: List[int] = []
    for p in range(syl[-1]["phrase"] + 1):
        n = sum(s["phrase"] == p for s in syl); k = max(1, int(np.ceil(n / longest)))
        sizes += [n // k + (i < n % k) for i in range(k)]
    out: List[int] = []                                                # a one-word phrase joins its neighbour
    for n in sizes:
        if out and (n < 3 or out[-1] < 3) and out[-1] + n <= longest:
            out[-1] += n
        else:
            out.append(n)
    return out


# ------------------------------------------------------------------ the tune

def new_tune(sizes: Sequence[int], style: str, seed: int = 0) -> Dict[str, Any]:
    """Rhythm and melody by rule: important syllables on strong beats, chord notes on strong beats, small steps, form A A B A, ends at home."""
    st = NEW[style]; rng = np.random.default_rng(1000 + seed); metric = np.array([5, 2, 3, 2, 4, 2, 3, 1.5])
    shapes = {c: np.interp(np.linspace(0, 1, 9), [0, .3, .7, 1], rng.permutation(v) + rng.uniform(-1, 1, 4)) for c, v in (("A", [0, 4, 7, 3]), ("B", [7, 12, 9, 5]))}
    taste = {c: rng.uniform(0, .9, 32) for c in "AB"}; slots: List[Tuple[int, int]] = []; ends = []; start = 0; form = []
    for i, n in enumerate(sizes):
        c = "AABA"[i % 4] if len(sizes) > 2 else "AB"[i % 2]; bars = 1 if n <= 4 else 2; S = 8 * bars; last = S - (4 if n <= S - 4 else 3)
        w = np.tile(metric, bars)[:last + 1] + taste[c][:last + 1]; w[0] = w[last] = 99
        for s in sorted(np.argsort(-w, kind="stable")[:n]):
            slots.append((start + int(s), S)); form.append((c, s / S))
        ends.append(len(slots) - 1); start += S
    bars = start // 8; chords = [st["prog"][b % 4] for b in range(bars)]; chords[-1] = st["prog"][0]
    if bars > 1:
        chords[-2] = (7, "M")
    cand = np.array([k for k in range(-5, 15) if k % 12 in st["scale"]]); cost = np.zeros((len(slots), len(cand)))
    for i, (s, _) in enumerate(slots):
        r, q = chords[s // 8]; tones = {(r + x) % 12 for x in Q[q]}; strong = s % 4 == 0 or i in ends
        cost[i] = [(0 if k % 12 in tones else 4.0 if strong else .8) + .22 * abs(k - np.interp(form[i][1] * 8, range(9), shapes[form[i][0]])) for k in cand]
    cost[-1] += np.where(cand % 12 == 0, 0, 50.0); leap = np.abs(cand[:, None] - cand[None]); move = np.where(leap == 0, .9, .15 * leap + np.where(leap > 5, 1.2 * (leap - 5), 0))
    back = np.zeros(cost.shape, int); acc = cost[0]
    for i in range(1, len(slots)):
        tot = acc[:, None] + move; back[i] = tot.argmin(0); acc = tot.min(0) + cost[i]
    path = [int(acc.argmin())]
    for i in range(len(slots) - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    on = [s / 2 for s, _ in slots]; end = on[1:] + [start / 2]
    return dict(notes=[dict(beat=a, beats=b - a, semi=int(cand[k])) for a, b, k in zip(on, end, reversed(path))], chords=[(4.0 * b, 4.0, *c) for b, c in enumerate(chords)], beats=start / 2)


def known_tune(n: int, style: str) -> Dict[str, Any]:
    """The first n notes of a known tune (it starts again when the words are longer), finishing the last bar."""
    k = KNOWN[style]; notes, b = [], 0.0
    for i in range(n):
        s, d = k["notes"][i % len(k["notes"])]; notes.append(dict(beat=b, beats=d, semi=s)); b += d
    total = 4 * float(np.ceil(b / 4)); notes[-1]["beats"] += total - b
    return dict(notes=notes, chords=[(2.0 * i, 2.0, *k["chords"][i % len(k["chords"])]) for i in range(int(total // 2))], beats=total)


# ------------------------------------------------------------------ the voice

def analyse_voice(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, syl: Sequence[Dict[str, float]]) -> Tuple[np.ndarray, ...]:
    """The slow part of singing: it depends only on the words, so one analysis serves many tunes."""
    import pyworld as pw
    x = _highpass_filter(np.asarray(x, np.float32), sr).astype(np.float64); tp = np.arange(int(len(x) / sr / FRAME_S) + 1) * FRAME_S; v = np.asarray(voiced, bool) & np.isfinite(f0) & (f0 > 0)
    src = np.interp(tp, t[v], f0[v]); near = np.interp(tp, t, v.astype(float)) > .5; core = np.zeros(len(tp), bool)
    for s in syl:
        core |= (tp >= s["v0"]) & (tp <= s["v1"])
    sf0 = np.where(near | core, src, 0.0); return x, tp, sf0, pw.cheaptrick(x, sf0, tp, sr), pw.d4c(x, sf0, tp, sr)


def sing(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, syl: Sequence[Dict[str, float]], notes: Sequence[Dict[str, Any]], total_s: float, voice: Optional[Tuple[np.ndarray, ...]] = None) -> np.ndarray:
    """notes: onset_s, duration_s, midi. The vowel starts on the beat, the consonant comes just before it, and the vowel fills the note.
    A note may have "steps": [(time_s, midi), ...], more pitches sung on the same vowel."""
    import pyworld as pw
    x, tp, sf0, sp, ap = voice if voice is not None else analyse_voice(x, sr, t, f0, voiced, syl)
    n = int(total_s / FRAME_S) + 1; out_t = np.arange(n) * FRAME_S; where = np.zeros(n); gain = np.zeros(n); pitch = np.zeros(n); inside = np.zeros(n, bool)
    lead = [min(.22, max(.03, s["v0"] - max(s["on"] - .12, (syl[i - 1]["v1"] + s["v0"]) / 2 if i else 0.0))) for i, s in enumerate(syl)]
    tail = [min(.18, max(.03, (min(s["off"] + .10, (s["v1"] + syl[i + 1]["v0"]) / 2 if i + 1 < len(syl) else s["off"] + .1) - s["v1"]))) for i, s in enumerate(syl)]
    level = np.array([np.sqrt(np.mean(x[int(s["v0"] * sr):max(int(s["v1"] * sr), int(s["v0"] * sr) + 32)] ** 2) + 1e-10) for s in syl]); even = np.clip((np.median(level) / level) ** .7, .4, 2.5)
    for i, (s, k) in enumerate(zip(syl, notes)):
        a = k["onset_s"]; z = a + k["duration_s"]
        if i + 1 < len(notes) and notes[i + 1]["onset_s"] - z < .05:
            z = notes[i + 1]["onset_s"] - lead[i + 1]
        else:
            z -= min(.12, .15 * k["duration_s"])
        z = max(z, a + .08); td = min(tail[i], .35 * (z - a)); knots_t = [a - lead[i], a, z - td, z]; knots_s = [s["v0"] - lead[i], s["v0"], s["v1"], s["v1"] + tail[i]]
        m = (out_t >= knots_t[0]) & (out_t < z); where[m] = np.interp(out_t[m], knots_t, knots_s)
        e = np.interp(out_t[m], [knots_t[0], knots_t[0] + .012, a + .04, a + .5 * (z - a), z - .03, z], [.0 if not inside[max(0, np.flatnonzero(m)[0] - 1)] else .6, .9, 1, 1, .95, .7]); gain[m] = even[i] * e; inside |= m
        pitch[(out_t >= a - lead[i]) & (out_t < z + .05)] = k["midi"]
        for at, midi in k.get("steps", ()):
            pitch[(out_t >= at) & (out_t < z + .05)] = midi
        held = k["steps"][-1][0] if k.get("steps") else a
        if a + k["duration_s"] - held >= .55:                          # vibrato grows after the note has settled
            u = np.clip((out_t[m] - held - .25) / .3, 0, 1); pitch[m] += .3 * u * np.sin(2 * np.pi * 5.4 * (out_t[m] - held))
    good = np.flatnonzero(pitch > 0); pitch = np.interp(np.arange(n), good, pitch[good]); w = np.hanning(15); w /= w.sum(); pitch = np.convolve(np.pad(pitch, 7, mode="edge"), w, "valid")     # 70 ms glide between notes
    j = np.clip(where / FRAME_S, 0, len(tp) - 1.001); lo = j.astype(int); fr = (j - lo)[:, None]
    S = np.exp((1 - fr) * np.log(sp[lo] + 1e-16) + fr * np.log(sp[lo + 1] + 1e-16)) * (gain ** 2)[:, None] + 1e-16; A = np.clip((1 - fr) * ap[lo] + fr * ap[lo + 1], 1e-6, 1 - 1e-6)
    y = pw.synthesize(np.where(inside & (sf0[np.round(j).astype(int)] > 0), 440 * 2 ** ((pitch - 69) / 12), 0.0), np.ascontiguousarray(S), np.ascontiguousarray(A), sr, FRAME_S * 1000)
    return y[:int(total_s * sr)].astype(np.float32)


def _room(y: np.ndarray, sr: int, wet: float = 0.08) -> np.ndarray:
    """A short, soft room so the voice sits with the music."""
    t = np.arange(int(1.1 * sr)) / sr; ir = np.random.default_rng(3).standard_normal(len(t)) * np.exp(-t * 6.0) * np.clip((t - .018) / .01, 0, 1)
    k = np.hanning(9); ir = np.convolve(ir, k / k.sum(), "same"); ir /= np.sqrt(np.sum(ir ** 2))
    return (y + wet * fftconvolve(y, ir)[:len(y)]).astype(np.float32)


# ------------------------------------------------------------------ the music

def band(chords: Sequence[Tuple[float, float, int, str]], tonic: int, beat_s: float, offset_s: float, total_s: float, sr: int, sad: bool) -> np.ndarray:
    """Soft piano pattern, bass and light drums. chords: (beat, beats, semitones above home, quality)."""
    out = np.zeros(int(total_s * sr) + sr, np.float64); rng = np.random.default_rng(5)

    def add(at: float, y: np.ndarray) -> None:
        a = int(at * sr)
        if 0 <= a < len(out):
            y = y[:len(out) - a]; out[a:a + len(y)] += y

    def pluck(midi: int, dur: float, g: float, dark: float = 1.0) -> np.ndarray:
        t = np.arange(int(dur * sr)) / sr; f = 440 * 2 ** ((midi - 69) / 12)
        return g * sum(np.sin(2 * np.pi * f * h * (1 + .0004 * h * h) * t) * np.exp(-t * (1.3 + 1.1 * h * dark)) / h ** 1.4 for h in range(1, 7)) * np.minimum(1, t / .004) * np.minimum(1, (dur - t) / .05)
    kick_t = np.arange(int(.22 * sr)) / sr; kick = .42 * np.sin(2 * np.pi * (48 * kick_t + 14 * (1 - np.exp(-kick_t * 30)) / 3)) * np.exp(-kick_t * 16)
    ht = np.arange(int(.06 * sr)) / sr; hat = .035 * np.diff(rng.standard_normal(len(ht) + 1)) * np.exp(-ht * 70); st = np.arange(int(.16 * sr)) / sr; snare = .07 * rng.standard_normal(len(st)) * np.exp(-st * 26)
    low = 36 + (tonic - 36) % 12
    for b, n, r, q in chords:
        root = low + r - (12 if low + r > 47 else 0); tri = sorted(55 + (tonic + r + i - 55) % 12 for i in Q[q])
        add(offset_s + b * beat_s, pluck(root, min(n, 4) * beat_s, .26, .6))
        for k in range(int(n * 2)):
            at = offset_s + (b + k / 2) * beat_s
            if k % 4 == 0:
                [add(at + .012 * i, pluck(m, 1.9 * beat_s, .085)) for i, m in enumerate(tri)]
            else:
                add(at, pluck(tri[k % 3] + (12 if k % 4 == 2 else 0), 1.2 * beat_s, .055))
    for b in range(int(sum(c[1] for c in chords))):
        at = offset_s + b * beat_s; add(at, kick if b % 2 == 0 else (snare if not sad else 0 * snare)); add(at + beat_s / 2, hat)
    return out[:int(total_s * sr)].astype(np.float32)


def make_song(x: np.ndarray, sr: int, times_s: np.ndarray, f0_hz: np.ndarray, voiced: np.ndarray, spans: Sequence[Any], median_hz: float, style: str = "new_bright", seed: int = 0) -> Optional[Dict[str, Any]]:
    """Returns voice, song (voice with music) and the exact score, or None when fewer than 3 syllables were found."""
    if style not in STYLES:
        raise ValueError(f"Unknown tune: {style}")
    spans = drop_quiet(spans, x, sr) if len(spans) else []; syl = clean_syllables(spans)
    if len(syl) < 3:
        return None
    known = style in KNOWN; pace = float(np.median(np.diff([s["v0"] for s in syl])))
    bpm = float(np.clip(60 / (1.9 * pace), 92, 132)) if known else float(np.clip(30 / (1.25 * pace), 76, 116)); beat = 60 / round(bpm)
    room = int((MAX_SONG_S - 6 * beat) / beat); used = len(syl)
    while True:                                                        # drop words that would make the song too long
        tune = known_tune(used, style) if known else new_tune(phrase_sizes(syl[:used]), style, seed)
        if tune["beats"] <= room or used <= 3:
            break
        used -= 1
    syl = syl[:used]; semi = np.array([k["semi"] for k in tune["notes"]]); w = np.array([k["beats"] for k in tune["notes"]]); centre = 69 + 12 * np.log2(median_hz / 440) + (5 if median_hz < 150 else 3)
    tonic = int(round(centre - (semi * w).sum() / w.sum())); minor = not known and NEW[style]["minor"]
    offset = 4 * beat; total = offset + tune["beats"] * beat + 1.2                          # one bar of music first
    notes = [dict(onset_s=round(offset + k["beat"] * beat, 4), duration_s=round(k["beats"] * beat, 4), midi=tonic + k["semi"]) for k in tune["notes"]]
    voice = sing(x, sr, np.asarray(times_s, float), np.asarray(f0_hz, float), np.asarray(voiced, bool), syl, notes, total); voice = _room(voice, sr)
    first = tune["chords"][0]; music = band([(-4.0, 4.0, first[2], first[3])] + tune["chords"] + [(tune["beats"], 1.0, tune["chords"][-1][2], tune["chords"][-1][3])], tonic, beat, offset, total, sr, minor)
    rms = lambda y: float(np.sqrt(np.mean(np.square(y, dtype=np.float64)) + 1e-12)); voice = voice * (.11 / rms(voice)); song = voice + music * (.055 / rms(music))
    for y in (voice, song):
        y *= min(1.0, .93 / float(np.abs(y).max()))
    return dict(voice=voice.astype(np.float32), song=song.astype(np.float32), score=dict(style=style, title=STYLES[style], seed=seed, tempo_bpm=60 / beat, metre=4, first_beat_s=round(offset, 4), tonic_pc=tonic % 12, mode="minor" if minor else "major",
                bars=int(tune["beats"] // 4), notes=notes, chords=[dict(start_s=round(offset + b * beat, 4), end_s=round(offset + (b + n) * beat, 4), root_pc=(tonic + r) % 12, quality="min" if q == "m" else "maj") for b, n, r, q in tune["chords"]],
                syllables_found=len(clean_syllables(spans)), syllables_sung=used, source="chosen by the user or written by rule, not found in the speech"))
