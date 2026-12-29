"""Guess a beat from when the notes start. Used only when nobody captured or tapped one, and always marked as a guess."""
import numpy as np

ONE_NOTE_SHARE = 0.8


def tune_warning(notes, duration_s):
    """A plain sentence when there is little tune to put chords to, else None."""
    total = sum(n["duration_s"] for n in notes)
    if total <= 0:
        return "We did not hear a tune."
    pitch = [int(round(n["pitch_midi"])) for n in notes]
    near = max(sum(n["duration_s"] for n, p in zip(notes, pitch) if p in (k, k + 1)) for k in set(pitch) | {p - 1 for p in pitch}) / total
    if near >= ONE_NOTE_SHARE:
        return "We heard mostly one note. Chords need a tune that goes up and down, so they may sound plain."
    if duration_s > 4 and total < 0.35 * duration_s:
        return f"We only heard about {total:.0f} seconds of singing in {duration_s:.0f} seconds. Sing a little louder or closer to the microphone."
    return None


def guess_beat(notes, lo=70.0, hi=140.0):
    """{'tempo_bpm', 'first_beat_s', 'fit'} or None. ``fit`` is 0 to 1: how well note starts sit on the grid. It is not a chance of being right."""
    n = [x for x in notes if x["duration_s"] >= .06]
    if len(n) < 6:
        return None
    on = np.array([x["onset_s"] for x in n]); w = np.minimum([x["duration_s"] for x in n], 1.0); w = w / w.sum()
    best = None
    for bpm in np.arange(lo, hi, .5):
        p = 60 / bpm; z = [np.sum(w * np.exp(-2j * np.pi * k * on / p)) for k in (1, 2, 4)]     # beat, half beat, quarter beat
        ph = np.arange(0, 1, 1 / 48); c = sum(a * np.real(q * np.exp(2j * np.pi * k * ph)) for a, k, q in zip((.5, .3, .2), (1, 2, 4), z))
        j = int(c.argmax()); s = float(c[j]) - .3 * np.log2(bpm / 100) ** 2
        if best is None or s > best[0]:
            best = (s, bpm, ph[j] * p, float(c[j]))
    _, bpm, ph, fit = best; p = 60 / bpm
    pos = np.round((on - ph) / p).astype(int); near = np.abs(on - ph - pos * p) < .2 * p
    weight = [w[near & (pos % 4 == k)].sum() for k in range(4)]; weight[int(pos[0]) % 4] += .08     # people usually start on beat 1
    k = int(np.argmax(weight))
    return {"tempo_bpm": float(bpm), "first_beat_s": round(float(ph + k * p), 4), "fit": round(max(0.0, fit), 3)}
