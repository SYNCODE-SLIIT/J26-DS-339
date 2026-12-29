"""How good is the beat guess, on 20 s of clean melodies with known (fitted) beats? Run with pp1_demo/.venv. Change of chords, not quality."""
import glob, importlib.util, json, sys
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[1]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(W / "bpdr_sts/tools"))
import input_sensitivity_pilot as P
sp = importlib.util.spec_from_file_location("bg", W / "source/bpdr_input/studio/beat_guess.py"); bg = importlib.util.module_from_spec(sp); sp.loader.exec_module(bg)
files = sorted(glob.glob(str(P.ROOT / "experiments/pasan/dataset/Hooktheory_Test_MIDI/*.mid"))); np.random.default_rng(339).shuffle(files); songs = [s for s in map(P.song, files) if s]
rng = np.random.default_rng(7); T = np.arange(.5, 19, .1); rows = []
def chords(n, p, start, k):
    line = start - np.ceil(start / (4 * p)) * 4 * p; m = [dict(x, onset_s=x["onset_s"] - line) for x in n]; c = P.plan(m, P.grid(p, 0, int(np.ceil((20 - line) / (4 * p)))), k)
    return [next((f"{b['root_pc']}{b['family']}" for b in c if b["start_s"] + line <= t < b["end_s"] + line), "-") for t in T]
for s in songs:
    lead = float(rng.uniform(.2, 2)); n = [dict(x, onset_s=x["onset_s"] + lead + float(rng.normal(0, .03))) for x in s["notes"] if x["onset_s"] < 18 - lead]
    g = bg.guess_beat(n)
    if g is None: continue
    p = 60 / g["tempo_bpm"]; r = p / s["p"]; ref = chords(n, s["p"], lead, s["tonic"]); same = lambda c: float(np.mean([a == b for a, b in zip(c, ref)])); d = (g["first_beat_s"] - lead) / s["p"]
    off = abs(d - round(d)); rows.append(dict(fit=g["fit"], tempo=abs(r - 1) < .04, tempo_or_double=min(abs(r - 1), abs(r - 2), abs(r - .5)) < .04, beat=abs(r - 1) < .04 and off < .15, bar=abs(r - 1) < .04 and off < .15 and round(d) % 4 == 0, chords_guess=same(chords(n, p, g["first_beat_s"], s["tonic"])), chords_120=same(chords(n, .5, 0, s["tonic"]))))
o = dict(songs=len(rows), note="30 ms timing noise added; real singing is less even", **{k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]})
D = np.array([r["chords_guess"] - r["chords_120"] for r in rows]); b = D[rng.integers(0, len(D), (5000, len(D)))].mean(1); o["guess_minus_120"] = [round(float(v), 3) for v in (D.mean(), *np.percentile(b, [2.5, 97.5]))]
(W / "results/studio/context/beat_guess_dev.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
