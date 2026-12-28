"""Listening examples for randomly drawn test songs, singing-only setup.  python -m p5a.listen
Synthesised melody plus chords: the real progression, our three, and a pop loop, in random order. Writes suggestions/."""
import html
import json
import pickle
import subprocess
import wave

import numpy as np

from .auto import AUTO, ROOT
from .harmony import FAMILY_PCS
from .loopfit import LCFG, three
from .suggest import load, loops, moves
from .theory_check import NAMES, name

SR, BARS, OUT = 22050, 16, ROOT / "suggestions"
FAM = ["", "m", "7", "dim", "m7b5", "aug", "sus4"]


def tone(f, d, parts, a=.01, r=.06):
    t = np.arange(int(d * SR)) / SR
    x = sum(w * np.sin(2 * np.pi * f * k * t) for k, w in parts)
    return x * np.minimum(1, t / a) * np.minimum(1, (d - t).clip(0) / r)


def render(notes, chords, pos, beat, path):
    x = np.zeros(int((len(chords) + 2) * beat * SR))
    def put(s, y):
        i = int(s * SR)
        x[i:i + len(y)] += y[:len(x) - i]
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    for s, e, m in notes:
        if e - s > .05:
            put(s * beat, .30 * tone(hz(m), (e - s) * beat, ((1, 1), (2, .35), (3, .15))))
    i = 0
    while i < len(chords):  # one block per chord, struck again on each beat 1
        j = i + 1
        while j < len(chords) and chords[j] == chords[i] and pos[j] != 0:
            j += 1
        r, f = divmod(int(chords[i]), 7)
        for m in [36 + r] + [48 + (r + p) % 12 + (12 if (r + p) % 12 < 4 else 0) for p in FAMILY_PCS[f]]:
            put(i * beat, .10 * tone(hz(m), (j - i) * beat, ((1, 1), (2, .4), (3, .2), (4, .1))))
        i = j
    x = (x / max(abs(x).max(), 1e-6) * .9 * 32767).astype(np.int16)
    w = path.with_suffix(".wav")
    with wave.open(str(w), "wb") as h:
        h.setnchannels(1), h.setsampwidth(2), h.setframerate(SR), h.writeframes(x.tobytes())
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "64000", str(w), str(path)], check=True)
    w.unlink()


def sheet(c, pos, shift):
    """Bars of chords; a chord that continues is not repeated inside a bar."""
    bars, cur = [], []
    for t, x in enumerate(c):
        if pos[t] == 0 and t:
            bars.append(" ".join(cur))
            cur = []
        if not cur or c[t - 1] != x:
            cur.append(f"{NAMES[(x // 7 + shift) % 12]}{FAM[x % 7]} ({name(x)})")
    return " | ".join(bars + [" ".join(cur)])


if __name__ == "__main__":
    W = moves()
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    c = json.loads(LCFG.read_text())
    Q, E = load("test", True)
    rng = np.random.default_rng(2026)
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    md, key, body, used = ["# Suggested progressions", "", "Randomly drawn test songs, first scored 16 bars. The key is found from the singing alone. Vertical lines separate bars; Roman numerals follow the key the program found.", ""], {}, [], 0
    for i in rng.permutation(len(E)):
        e, s = E[i], S[E[i]["id"]]
        y, pos = e["y"], e["pos"]
        d = [a for a in np.flatnonzero(pos == 0) if a + 4 * BARS <= len(y) and (y[a:a + 4 * BARS] >= 0).all() and e["eval"][a:a + 4 * BARS].all() and (s["meter"][a:a + 4 * BARS] == 4).all()]
        if not d:
            continue
        a, b = d[0], d[0] + 4 * BARS
        used += 1
        shift = int((s["chord_abs"][a] // 7 - y[a] // 7) % 12)
        P = three(Q[i], pos, *c, W)
        V = {"real": y, "safe": P[0], "loop 1": P[1], "loop 2": P[2], "famous loop": loops(e)[0]}
        n = s["notes"][s["src"] == 0]
        n = n[(n[:, 1] > a) & (n[:, 0] < b)].astype(float)
        n[:, :2] = np.clip(n[:, :2], a, b) - a
        order, beat = rng.permutation(list(V)), 60 / float(np.clip(s["stats"]["bpm"], 50, 200))
        md += [f"## Song {used}: {s['title']} ({s['artist']})", "", *(f"- **{k}** ({(v[a:b] == y[a:b]).mean():.0%} exact): {sheet(v[a:b], pos[a:b], shift)}" for k, v in V.items()), ""]
        rows = []
        for L, k in zip("ABCDE", order):
            f = OUT / f"audio/song{used}_{L}.m4a"
            render(n, np.where(True, (V[k][a:b] + 7 * shift) % 84, 0), pos[a:b], beat, f)
            key[f"song{used}_{L}"] = str(k)
            rows.append(f"<p><b>{L}</b> <audio controls preload='none' src='audio/{f.name}'></audio></p>")
        body.append(f"<h2>Song {used}</h2>" + "".join(rows))
        if used == 6:
            break
    (OUT / "chord_sheets.md").write_text("\n".join(md))
    (OUT / "answer_key.json").write_text(json.dumps(key, indent=1))
    (OUT / "listening_test.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Listening test</title><style>body{font:16px system-ui;max-width:640px;margin:2rem auto;padding:0 1rem}</style><h1>Listening test</h1><p>Each song has the same melody with five different chord progressions. Rate each one from 1 (does not fit) to 5 (fits very well).</p>" + "".join(body) + "</html>")
    print("songs", used, "files", len(list((OUT / "audio").iterdir())))
