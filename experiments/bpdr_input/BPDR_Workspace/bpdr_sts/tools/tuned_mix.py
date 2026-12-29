"""The person's own voice, unchanged, with music in a chosen key that is tuned to the singer.
Same music as hum_tune.add_chords; that one always plays at standard pitch, which can be up to half a semitone away from the singer."""
import numpy as np
from bpdr_sts.hum_tune import band, pick_chords, read_hum
def mix(x, sr, notes, key, beat, tune=0., shift=0):
    """notes: on, off, cents (above A440, as sung). tune: semitones to add to the sung notes to reach standard pitch. shift: moves the finished music by semitones (only for a wrong example)."""
    N = [dict(n, cents=n["cents"] + 100 * tune) for n in notes]; r = read_hum(N, key_hint=key, beat_hint=beat); song = r["versions"]["song"]; sec = 60 / r["tempo_bpm"]; first = N[0]["on"] - r["versions"]["close"][0]["beat"] * sec; ch = pick_chords(song, r["key_pc"], r["mode"]); wait = max(0., -first); start = first + wait
    v = np.concatenate([np.zeros(int(wait * sr)), np.asarray(x, float)]); total = max(len(v) / sr, start + 4 * len(ch) * sec) + 1.; v = np.pad(v, (0, max(0, int(total * sr) - len(v))))[: int(total * sr)]
    m = band(ch, 48 + r["key_pc"] - tune + shift, sec, start, total, sr, r["mode"] == "minor")[: len(v)]; m = np.pad(m, (0, len(v) - len(m))); on = np.abs(v) > .02 * np.abs(v).max(); rms = lambda y: float(np.sqrt(np.mean(np.square(y)) + 1e-12)); out = v * (.1 / rms(v[on])) + m * (.05 / rms(m)); out *= min(1., .93 / np.abs(out).max())
    return dict(song=out.astype(np.float32), voice=v * (.1 / rms(v[on])), music=m * (.05 / rms(m)), key_pc=r["key_pc"], mode=r["mode"], tempo_bpm=r["tempo_bpm"], wait=wait, start=start, chords=[(start + b * sec, start + (b + n) * sec, (r["key_pc"] + k + i) % 12) for b, n, k, q in ch for i in ((0, 3, 7) if q == "m" else (0, 4, 7))])
