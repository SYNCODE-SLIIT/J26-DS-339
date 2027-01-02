"""Listening examples for six randomly drawn test songs, then famous songs, singing-only setup.  python -m p5a.listen [FOLDER]
Synthesised melody plus chords: the real progression, our three, and a pop loop, in random order. Writes suggestions/."""
import html
import json
import pickle
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import torch

from .auto import AUTO, CKPT, MODELS, ROOT, corpus, make
from .dataset import eval_mask, prepare
from .harmony import FAMILY_PCS
from .keyfinder import feats, setup
from .keymix import rolled
from .loopfit import LCFG, three
from .suggest import load, loops, moves
from .theory_check import NAMES, name
from .train import DEV, predict

SR, BARS, OUT = 22050, 16, ROOT / "suggestions"
FAM = ["", "m", "7", "dim", "m7b5", "aug", "sus4"]
# From Pasan's list of famous songs, the ones that were extracted by R06. All of them were TRAINING songs.
FAMOUS = ["nyuo9-OjNNg", "ZVgHPSyEIqk", "DEiK1hzfMPM", "6zfohyVDIG8", "9vDIzVuDzTs", "OXrA-66bdiY"]


def tone(f, d, parts, a=.01, r=.06):
    t = np.arange(int(d * SR)) / SR
    x = sum(w * np.sin(2 * np.pi * f * k * t) for k, w in parts)
    return x * np.minimum(1, t / a) * np.minimum(1, (d - t).clip(0) / r)


def render(notes, chords, pos, beat, path, melody_only=False, rate=64000):
    x = np.zeros(int((len(chords) + 2) * beat * SR))
    def put(s, y):
        i = int(s * SR)
        x[i:i + len(y)] += y[:len(x) - i]
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    for s, e, m in notes:
        if e - s > .05:
            put(s * beat, .30 * tone(hz(m), (e - s) * beat, ((1, 1), (2, .35), (3, .15))))
    i = len(chords) if melody_only else 0
    while i < len(chords):  # one block per chord, struck again on each beat 1
        j = i + 1
        while j < len(chords) and chords[j] == chords[i] and pos[j] != 0:
            j += 1
        if chords[i] < 0:  # no chord
            i = j
            continue
        r, f = divmod(int(chords[i]), 7)
        for m in [36 + r] + [48 + (r + p) % 12 + (12 if (r + p) % 12 < 4 else 0) for p in FAMILY_PCS[f]]:
            put(i * beat, .10 * tone(hz(m), (j - i) * beat, ((1, 1), (2, .4), (3, .2), (4, .1))))
        i = j
    x = (x / max(abs(x).max(), 1e-6) * (.45 if melody_only else .9) * 32767).astype(np.int16)
    w = path.with_suffix(".wav")
    with wave.open(str(w), "wb") as h:
        h.setnchannels(1), h.setsampwidth(2), h.setframerate(SR), h.writeframes(x.tobytes())
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", str(rate), str(w), str(path)], check=True)
    w.unlink()


def sheet(c, pos, shift):
    """Bars of chords; a chord that continues is not repeated inside a bar."""
    bars, cur = [], []
    for t, x in enumerate(c):
        if pos[t] == 0 and t:
            bars.append(" ".join(cur))
            cur = []
        if not cur or c[t - 1] != x:
            cur.append("N.C." if x < 0 else f"{NAMES[(x // 7 + shift) % 12]}{FAM[x % 7]} ({name(x)})")
    return " | ".join(bars + [" ".join(cur)])


def voice(songs, km, run="R06", names=("J_key", "BiLSTM_key")):
    """Singing-only probabilities as in p5a.newkey (two likeliest keys combined), for any songs."""
    z = np.load(ROOT / "auto_keyfinder.npz")
    E, D, w = [], [], []
    for s in songs:
        s["_key"], s["margin"] = km.estimate(s)
        k = km.estimate(s, modulate=False, use_chords=False)[0]
        e = prepare(s, k)
        e["eval"] = eval_mask(prepare(s, s["_key"]))
        l = feats(s) / z["sc"] @ z["w"]
        P = np.exp(l - l.max()) / np.exp(l - l.max()).sum()
        top = np.argsort(-P)[:2]
        E.append(e), D.append([int(x) for x in (k[0] - top) % 12]), w.append(P[top])
    Q = [0] * len(E)
    for n in names:
        fs = sorted((CKPT / f"auto/{run}").glob(f"{n}@s[0-9].pt"))
        for f in fs:
            m = make(n)
            m.load_state_dict(torch.load(f, weights_only=False, map_location=DEV)["model"])
            for r in range(2):
                c = corpus([rolled([e], d[r])[0] for e, d in zip(E, D)], MODELS[n].get("L", 64))
                for i, (_, l) in enumerate(predict(m, c)):
                    Q[i] = Q[i] + w[i][r] * np.roll(np.exp(l), -7 * D[i][r], 1) / len(fs) / len(names)
    return Q, E


def excerpt(e, s, meter=4):
    """First scored run of 16 whole bars, or None."""
    y, pos, L = e["y"], e["pos"], meter * BARS
    d = [a for a in np.flatnonzero(pos == 0) if a + L <= len(y) and (y[a:a + L] >= 0).all() and e["eval"][a:a + L].all() and (s["meter"][a:a + L] == meter).all()]
    return (d[0], d[0] + L) if d else None


def example(num, q, e, s, a, b, c, W, rng, md, key):
    """Renders beats a to b of one song and returns its part of the page. Where the real song has no chord, every version is silent."""
    y, pos = e["y"], e["pos"]
    on = y >= 0
    t = a + int(on[a:b].argmax())
    shift = int((s["chord_abs"][t] // 7 - y[t] // 7) % 12)
    P = three(q, pos, *c, W)
    V = {"real": y, "safe": P[0], "loop 1": P[1], "loop 2": P[2], "famous loop": loops(e)[0]}
    V = {k: np.where(on, v, -1) for k, v in V.items()}
    ok = on[a:b]
    n = s["notes"][s["src"] == 0]
    n = n[(n[:, 1] > a) & (n[:, 0] < b)].astype(float)
    n[:, :2] = np.clip(n[:, :2], a, b) - a
    order, beat = rng.permutation(list(V)), 60 / float(np.clip(s["stats"]["bpm"], 50, 200))
    md += [f"## Song {num}: {s['title']} ({s['artist']})", "", *(f"- **{k}** ({(v[a:b] == y[a:b])[ok].mean():.0%} exact): {sheet(v[a:b], pos[a:b], shift)}" for k, v in V.items()), ""]
    f = OUT / f"audio/song{num}_melody.m4a"
    render(n, y[a:b], pos[a:b], beat, f, melody_only=True)
    rows = [f"<p><b>Melody only</b> (no chords, do not rate) <audio controls preload='none' src='audio/{f.name}'></audio></p>"]
    for L, k in zip("ABCDE", order):
        f = OUT / f"audio/song{num}_{L}.m4a"
        render(n, np.where(ok, (V[k][a:b] + 7 * shift) % 84, -1), pos[a:b], beat, f)
        key[f"song{num}_{L}"] = str(k)
        rows.append(f"<p><b>{L}</b> <audio controls preload='none' src='audio/{f.name}'></audio></p>")
    return "".join(rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    W = moves()
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    c = json.loads(LCFG.read_text())
    Q, E = load("test", True)
    rng = np.random.default_rng(2026)
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    md, key, body, used = ["# Suggested progressions", "", "Randomly drawn test songs, first scored 16 bars. The key is found from the singing alone. Vertical lines separate bars; Roman numerals follow the key the program found.", ""], {}, [], 0
    for i in rng.permutation(len(E)):
        s = S[E[i]["id"]]
        x = excerpt(E[i], s)
        if not x:
            continue
        used += 1
        body.append(f"<h2>Song {used}</h2>" + example(used, Q[i], E[i], s, *x, c, W, rng, md, key))
        if used == 6:
            break
    km = setup()[3]
    # The same code must reproduce the saved test probabilities before it is used on other songs.
    t = [0, 1, 2]
    q, e = voice([S[E[i]["id"]] for i in t], km)
    gap = max(float(np.abs(a - Q[i]).max()) for a, i in zip(q, t))
    assert gap < 1e-3 and all((a["y"] == E[i]["y"]).all() and (a["eval"] == E[i]["eval"]).all() for a, i in zip(e, t)), gap
    print("saved test probabilities reproduced, largest difference", gap)
    rng = np.random.default_rng(2027)
    md += ["# Famous songs", "", "These songs were in the training data, so the scores are too good and say nothing about new songs. Whole songs, not excerpts. N.C. means no chord in the original; every version is silent there.", ""]
    body.append("<h1>Famous songs</h1><p>These are full songs. You may know these songs. Rate how well the chords fit the melody, not how close they are to the original.</p>")
    F = [S[i] for i in FAMOUS]
    for q, e, s in zip(*voice(F, km), F):
        if not excerpt(e, s, int(np.bincount(s["meter"]).argmax())):  # quality check only; the whole song is rendered
            print("skipped, no 16 scored bars in a row:", s["title"], "| scored beats", int(e["eval"].sum()))
            continue
        used += 1
        body.append(f"<h2>Song {used}: {html.escape(s['title'])} ({html.escape(s['artist'])})</h2>" + example(used, q, e, s, 0, len(e["y"]), c, W, rng, md, key))
        print("added", used, s["title"], "beats", len(e["y"]), "without a chord", int((e["y"] < 0).sum()))
    (OUT / "chord_sheets.md").write_text("\n".join(md))
    (OUT / "answer_key.json").write_text(json.dumps(key, indent=1))
    (OUT / "listening_test.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Listening test</title><style>body{font:16px system-ui;max-width:640px;margin:2rem auto;padding:0 1rem}</style><h1>Listening test</h1><p>Each song has the same melody with five different chord progressions. Play the melody on its own first if you like, then rate each version (A to E) from 1 (does not fit) to 5 (fits very well).</p>" + "".join(body) + "</html>")
    print("songs", used, "files", len(list((OUT / "audio").iterdir())))
