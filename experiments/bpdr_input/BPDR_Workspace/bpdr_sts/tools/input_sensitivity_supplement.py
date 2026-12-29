"""Follow-up to input_sensitivity_pilot.py on the same songs: the pilot's 'defaults' rows kept the correct first beat, and many songs
may already be near 120 BPM. Splits those rows by tempo and adds default tempo WITH a wrong first beat (key correct, and key C)."""
import json
import numpy as np, glob
import input_sensitivity_pilot as P
files = sorted(glob.glob(str(P.ROOT / "experiments/pasan/dataset/Hooktheory_Test_MIDI/*.mid"))); np.random.default_rng(339).shuffle(files)
songs = [s for s in map(P.song, files) if s]; pilot = json.loads(P.OUT.read_text("utf-8")); assert len(songs) == pilot["songs"]
near = np.array([abs(60 / s["p"] / 120 - 1) <= .02 for s in songs]); arms = {k: dict(planner=[], rule=[]) for k in ("key_correct", "key_C")}
rng = np.random.default_rng(340)
for s in songs:
    g = P.grid(s["p"], 0., 16); base = P.plan(s["notes"], g, s["tonic"]); ub = P.rule(s["notes"], g, s["tonic"]); start = float(rng.uniform(.5, 3.5)) * s["p"]
    for a, k in (("key_correct", s["tonic"]), ("key_C", 0)):
        b = P.grid(.5, start, 16); q = P.plan(s["notes"], b, k); t = np.arange(start + .02, min(b[-1]["end_s"], g[-1]["end_s"]) - .02, s["p"] / 4)
        same = lambda x, y: float(np.mean([u == v for u, v in zip(P.sample(x, t), P.sample(y, t))]))
        arms[a]["planner"].append(same(P.tri(q), P.tri(base))); arms[a]["rule"].append(same(P.rule(s["notes"], b, k), ub))
def ci(v, seed=339):
    v = np.array(v); ix = np.random.default_rng(seed).integers(0, len(v), (2000, len(v))); return [round(float(z), 3) for z in (v.mean(), *np.percentile(v[ix].mean(1), [2.5, 97.5]))]
far = ~near; per = pilot["per_song"]
out = dict(schema="input_sensitivity_supplement/0.1", songs=len(songs), songs_within_2pct_of_120bpm=int(near.sum()), songs_already_in_C=sum(s["tonic"] == 0 for s in songs), bpm_percentiles_5_50_95=[round(60 / float(np.percentile([s["p"] for s in songs], q)), 1) for q in (95, 50, 5)],
    not_near_120=dict(songs=int(far.sum()), **{c: {m: ci(np.array(per[c][m])[far]) for m in ("planner", "rule")} for c in ("defaults", "defaults_keyok")}),
    tempo_120_first_beat_wrong_by_half_to_3_5_beats={a: dict(all={m: ci(v) for m, v in d.items()}, not_near_120={m: ci(np.array(v)[far]) for m, v in d.items()}) for a, d in arms.items()})
(P.OUT.parent / "supplement.json").write_text(json.dumps(out, indent=1), "utf-8"); print(json.dumps(out, indent=1))
