"""Give one take and its musical setting to the team's chord models, and place the chords back on the singer's own time line."""
from pathlib import Path

import numpy as np
import soundfile as sf

from . import chords, consumer, evidence as E, musical_context as M, synth


def home_chord(tonic_pc, mode):
    return [48 + tonic_pc, 48 + tonic_pc + (4 if mode == "major" else 3), 55 + tonic_pc]


def render_key_question(notes, candidates, out_dir):
    """For each possible home: its chord, up to 6 s of the tune, its chord again. Which one sounds finished?"""
    names, first = [], notes[0]["onset_s"]
    last = max((n["onset_s"] + n["duration_s"] for n in notes)); a = max(first, last - 6.0)
    tail = [dict(n, onset_s=max(n["onset_s"], a) - a + 1.3) for n in notes if n["onset_s"] + n["duration_s"] > a + .05]
    end = 1.3 + last - a + .15
    for name, k in zip(("key_optA.wav", "key_optB.wav"), candidates):
        c = [{"start_s": s, "end_s": e, "midi": home_chord(**k)} for s, e in ((0, 1.1), (end, end + 1.6))]
        sf.write(Path(out_dir) / name, synth.mix(synth.render_notes(tail, end + 1.6), 1.3 * synth.render_chords(c, end + 1.6)), E.SR, subtype="PCM_16"); names.append(name)
    return names


def harmonize_take(notes, ctx):
    """Chords for one take. Raises ValueError when the key, tempo or first beat is unknown: no default is used in their place."""
    miss = M.missing_for_chords(ctx)
    if miss:
        raise ValueError("Missing: " + ", ".join(miss))
    bpm = float(ctx["tempo_bpm"]["value"]); lay = M.bar_layout(notes, bpm, float(ctx["first_beat_s"]["value"])); line, span = lay["bar_line_s"], lay["bars"] * lay["bar_s"]
    moved = []
    for n in notes:                                                               # time zero becomes the first bar line
        on, off = max(0.0, n["onset_s"] - line), min(span - 1e-3, n["onset_s"] + n["duration_s"] - line)      # just inside, so rounding never adds an empty bar
        if off - on > .02:
            moved.append(dict(n, onset_s=on, duration_s=off - on))
    # The models know keys as major keys, so a minor key is passed as its relative major.
    h = chords.harmonize(moved, bpm, M.relative_major(ctx["tonic_pc"]["value"], ctx["mode"]["value"]), ctx["genre"]["value"] or "UNK")
    back = [dict(c, start_s=c["start_s"] + line, end_s=c["end_s"] + line) for c in h["chords"] if c["start_s"] < min(span, h["duration_s"]) - 1e-6]
    return {"chords": back, "bars": lay["bars"], "bar_line_s": line, "models": h["models"], "note": h["note"] if lay["bars"] < 16 else None}


def accompany(joined, bar_line_s, bar_s, dur):
    """Bass and a softly plucked chord on every half bar and at every change. The chords themselves are not altered."""
    out = np.zeros(int(dur * E.SR) + 1, np.float32); half = bar_s / 2
    for c in joined:
        k = int(np.ceil((c["start_s"] - bar_line_s) / half - 1e-6)); hits = [c["start_s"]]
        while bar_line_s + k * half < c["end_s"] - .25 * half:
            h = bar_line_s + k * half; k += 1
            if h > hits[-1] + .4 * half:
                hits.append(h)
        for a, b in zip(hits, hits[1:] + [c["end_s"]]):
            for i, (p, g) in enumerate([(c["midi"][0] - 12, .16)] + [(m + 12, .075) for m in c["midi"]]):
                s0 = int((a + .012 * i) * E.SR); n = min(int((b - a + .12) * E.SR), len(out) - s0)
                if n < 200:
                    continue
                t = np.arange(n) / E.SR; f = 440 * 2 ** ((p - 69) / 12); y = sum(np.sin(2 * np.pi * f * h * t) * np.exp(-t * (1.1 + .9 * h)) / h ** 1.6 for h in (1, 2, 3, 4, 5))
                y *= np.minimum(1, t / .006) * np.minimum(1, (n - np.arange(n)) / (.1 * E.SR)); out[s0:s0 + n] += (g * y).astype(np.float32)
    return out


def make_chords(wav, ctx, out_path):
    """Team note finder on the accepted recording -> chords -> the singer's own voice with chords."""
    notes = consumer.shared_extractor_notes(wav)
    if not notes:
        raise RuntimeError("The team's note finder found no notes in this recording.")
    r = harmonize_take(notes, ctx); x, _ = E.load_mono(wav, max_s=None); dur = max(len(x) / E.SR, r["chords"][-1]["end_s"])
    audible = [dict(c, start_s=max(0.0, c["start_s"])) for c in r["chords"] if c["end_s"] > 0 and c["midi"]]
    joined = []
    for c in audible:                                                             # hold a repeated chord instead of striking it on every beat
        if joined and joined[-1]["midi"] == c["midi"] and abs(joined[-1]["end_s"] - c["start_s"]) < .01:
            joined[-1]["end_s"] = c["end_s"]
        else:
            joined.append(dict(c))
    bar_s = 240.0 / float(ctx["tempo_bpm"]["value"])
    sf.write(out_path, synth.mix(.6 * E.normalize(x), accompany(joined, r["bar_line_s"], bar_s, dur)), E.SR, subtype="PCM_16")
    return dict(r, notes_used=len(notes), chord_changes=len(joined))
