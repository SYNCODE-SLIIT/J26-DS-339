"""Which input mistakes change the team's real chord output most? (exploratory pilot, no training)

One property of a clean melody input is damaged at a time, then the team's saved planner (Pasan) and refiner (Rahul)
run unchanged. Score = share of time with the same root and family (planner) or same label (refiner) as the CLEAN
input gives. This is STABILITY, not chord accuracy: the melody files carry no chord labels. Beat grid and key are
fitted here, not annotated, so songs with a poor fit are left out. Teammates' files are only read.
Run from repo root: pp1_demo/.venv/Scripts/python.exe -B -X utf8 <this file> [n_songs]
"""
import glob, json, sys, time
from pathlib import Path
import numpy as np, mido, torch
OUT = Path(__file__).resolve().parents[1] / "results/input_sensitivity/pilot.json"
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from pp1_demo.adapters import pasan, rahul
from pp1_demo.contracts import Settings, sha
from pp1_demo import config
torch.set_num_threads(4)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
MAJ = [0, 2, 4, 5, 7, 9, 11]
MODEL = pasan.load(sha(config.PASAN), sha(config.PASAN_NOTEBOOK))[0]


def song(path):
    """Notes in seconds, plus a fitted 4/4 grid (segment start = first downbeat, whole bars) and major key."""
    m = mido.MidiFile(path); tick = m.ticks_per_beat; t = 0; on = {}; notes = []; seg = []
    for x in m.tracks[2]:
        t += x.time
        if x.type == "note_on" and x.velocity: on[x.note] = t
        elif x.type in ("note_on", "note_off") and x.note in on:
            a = on.pop(x.note); notes.append((a / tick, (t - a) / tick, x.note))
    t = 0
    for x in m.tracks[1]:
        t += x.time
        if x.type == "note_on" and x.velocity: seg.append(t / tick)
    if len(seg) != 2 or len(notes) < 24: return None
    a, z = seg; on = np.array([n[0] for n in notes]) - a; best = None
    for bars in range(16, 65):
        p = (z - a) / bars / 4
        if not 70 <= 60 / p < 140: continue
        r = on / p * 4; e = np.abs(r - np.round(r)).mean()          # mean miss from the 16th grid (chance = 0.25)
        if best is None or e < best[0]: best = (e, bars, p)
    if best is None or best[0] > .08: return None
    e, bars, p = best; end = 64 * p
    ns = [dict(pitch_midi=n[2], onset_s=max(n[0] - a, 0), duration_s=n[1]) for n in notes if -.1 < n[0] - a < end - .05]
    h = np.zeros(12)
    for n in ns: h[n["pitch_midi"] % 12] += n["duration_s"]
    if len(ns) < 24 or sum(n["onset_s"] < 16 * p for n in ns) < 4: return None      # the 4-bar case needs some melody
    fit = [h[[(k + d) % 12 for d in MAJ]].sum() / h.sum() + .02 * (h[k] + h[(k + 7) % 12]) / h.sum() for k in range(12)]
    k = int(np.argmax(fit)); s = sorted(fit)
    return dict(id=Path(path).stem, notes=ns, p=p, tonic=k, miss=e) if s[-1] > .93 and s[-1] - s[-2] > .005 else None


def grid(p, start, bars): return [dict(start_s=start + i * p, end_s=start + (i + 1) * p, beat_index=i, bar_number=i // 4, beat_position=i % 4 + 1, meter=4) for i in range(bars * 4)]


@torch.inference_mode()
def plan(notes, beats, tonic):
    """Same tensors as the demo adapter, without its exactly-16-bars check, so shorter input can be tried."""
    shift = ((-tonic + 6) % 12) - 6; a, z = beats[0]["start_s"], beats[-1]["end_s"]; d = z - a
    sel = [n for n in notes if n["onset_s"] < z and n["onset_s"] + n["duration_s"] > a]
    if not sel: return None
    tm = [[max(n["onset_s"], a) - a, min(n["onset_s"] + n["duration_s"], z) - max(n["onset_s"], a)] for n in sel]
    r, f = MODEL(dict(melody_pitch=torch.tensor([[n["pitch_midi"] + shift for n in sel]]), melody_time=torch.tensor([tm], dtype=torch.float32) / d,
        melody_padding_mask=torch.zeros((1, len(sel)), dtype=torch.bool), beat_time=torch.tensor([[[b["start_s"] - a, b["end_s"] - b["start_s"]] for b in beats]], dtype=torch.float32) / d,
        bar_index=torch.tensor([[b["bar_number"] for b in beats]]), beat_position=torch.tensor([[b["beat_position"] for b in beats]]),
        meter=torch.full((1, len(beats)), 4), beat_padding_mask=torch.zeros((1, len(beats)), dtype=torch.bool)))
    return [dict(b, root_pc=(int(i) + tonic) % 12, family=pasan.FAMILIES[int(j)]) for b, i, j in zip(beats, r[0].argmax(-1), f[0].argmax(-1))]


def rule(notes, beats, tonic):
    """Second consumer: per bar, the diatonic triad that covers most melody time."""
    out = []
    for i in range(0, len(beats), 4):
        a, z = beats[i]["start_s"], beats[i + 3]["end_s"]; h = np.zeros(12)
        for n in notes: h[n["pitch_midi"] % 12] += max(0, min(z, n["onset_s"] + n["duration_s"]) - max(a, n["onset_s"]))
        c = [(h[[(tonic + MAJ[(d + s) % 7]) % 12 for s in (0, 2, 4)]].sum() + 1e-3 * (7 - d), d) for d in range(7)]
        d = max(c)[1]; out.append((a, z, (tonic + MAJ[d]) % 12, d in (1, 2, 5)))
    return out


def sample(rows, t): return [next((r[2:] for r in rows if r[0] <= x < r[1]), None) for x in t]
def tri(c): return [(x["start_s"], x["end_s"], x["root_pc"], x["family"]) for x in c]


def damage(s, name, rng, other):
    n = [dict(x) for x in s["notes"]]; p, start, bars, k = s["p"], 0., 16, s["tonic"]
    def pick(q): return rng.random(len(n)) < q
    kind, _, v = name.partition("|"); v = float(v or 0)
    if kind == "key": k = int(k + v) % 12
    elif kind == "downbeat": start = v * p
    elif kind == "bpm": p = p / (1 + v)
    elif kind == "defaults": k, p = 0, .5
    elif kind == "defaults_keyok": p = .5
    elif kind == "semitone":
        for x, h in zip(n, pick(v)): x["pitch_midi"] += int(rng.choice([-1, 1])) * int(h)
    elif kind == "octave":
        for x, h in zip(n, pick(v)): x["pitch_midi"] += int(rng.choice([-12, 12])) * int(h)
    elif kind == "missing": n = [x for x, h in zip(n, pick(v)) if not h]
    elif kind == "split":
        n = [y for x, h in zip(n, pick(v)) for y in ([dict(x, duration_s=x["duration_s"] / 2), dict(x, onset_s=x["onset_s"] + x["duration_s"] / 2, duration_s=x["duration_s"] / 2)] if h else [x])]
    elif kind == "merge":                                            # a missed boundary: next note swallowed by the previous
        o = []
        for x, h in zip(n, pick(v)):
            if h and o: o[-1]["duration_s"] = x["onset_s"] + x["duration_s"] - o[-1]["onset_s"]
            else: o.append(x)
        n = o
    elif kind == "jitter":
        for x, d in zip(n, rng.normal(0, v, len(n))): x["onset_s"] = max(0, x["onset_s"] + d)
        n.sort(key=lambda x: x["onset_s"])
    elif kind == "bars": bars = int(v)
    elif kind == "loop":                                              # short take repeated until it fills 16 bars
        L = v * 4 * p; b = [x for x in n if x["onset_s"] < L]; n = [dict(x, onset_s=x["onset_s"] + i * L, duration_s=min(x["duration_s"], L - x["onset_s"])) for i in range(int(16 // v)) for x in b]
    elif kind == "other": f = p / other["p"]; n = [dict(pitch_midi=x["pitch_midi"] - other["tonic"] + k, onset_s=x["onset_s"] * f, duration_s=x["duration_s"] * f) for x in other["notes"]]
    if kind.startswith("defaults") or kind == "bpm": bars = 16
    return n, grid(p, start, bars), k


CONDS = ["key|7", "key|5", "key|9", "key|1", "downbeat|1", "downbeat|2", "bpm|0.03", "bpm|0.1", "bpm|1", "defaults", "defaults_keyok", "semitone|0.1", "semitone|0.25", "octave|0.1", "octave|0.25",
         "missing|0.1", "missing|0.25", "split|0.25", "split|0.5", "merge|0.25", "merge|0.5", "jitter|0.05", "bars|8", "bars|4", "loop|8", "loop|4", "other"]


def main():
    t0 = time.time(); files = sorted(glob.glob(str(ROOT / "experiments/pasan/dataset/Hooktheory_Test_MIDI/*.mid"))); np.random.default_rng(339).shuffle(files)
    songs = []; tried = 0
    for f in files:
        tried += 1; s = song(f)
        if s: songs.append(s)
        if len(songs) == N: break
    res = {c: dict(planner=[], refiner=[], rule=[]) for c in CONDS}; distinct = []; failed = {}
    for i, s in enumerate(songs):
        g = grid(s["p"], 0., 16); base = plan(s["notes"], g, s["tonic"]); st = lambda k: Settings(tonic_pc=k, genre="pop", bpdr_bypass=False)
        rb = [(c["start_s"], c["end_s"], c["label"]) for c in rahul.predict(s["notes"], base, st(s["tonic"]))["chords"]]; ub = rule(s["notes"], g, s["tonic"])
        distinct.append(len({(c["root_pc"], c["family"]) for c in base}))
        for c in CONDS:
            n, b, k = damage(s, c, np.random.default_rng([339, i, CONDS.index(c)]), songs[(i + 1) % len(songs)])
            q = plan(n, b, k)
            lo, hi = b[0]["start_s"], min(b[-1]["end_s"], g[-1]["end_s"])
            if c.startswith("loop"): hi = float(c.split("|")[1]) * 4 * s["p"]
            t = np.arange(lo + .02, hi - .02, s["p"] / 4)
            same = lambda x, y: float(np.mean([u == v for u, v in zip(sample(x, t), sample(y, t))]))
            res[c]["planner"].append(same(tri(q), tri(base))); res[c]["rule"].append(same(rule(n, b, k), ub))
            try: res[c]["refiner"].append(same([(z["start_s"], z["end_s"], z["label"]) for z in rahul.predict(n, q, st(k))["chords"]], rb))
            except Exception as e: failed[c] = failed.get(c, 0) + 1; last = repr(e)[:200]; failed[c + "_why"] = last
    r = np.random.default_rng(339); ix = r.integers(0, len(songs), (2000, len(songs)))
    def ci(v): v = np.array(v); return [round(float(z), 3) for z in (v.mean(), *np.percentile(v[ix].mean(1), [2.5, 97.5]))] if len(v) == len(songs) else None
    out = dict(schema="input_sensitivity_pilot/0.1", status="exploratory; stability against the clean-input prediction, NOT chord accuracy", songs=len(songs), files_tried=tried,
               beats="fitted, not annotated", key="fitted, not annotated", median_bpm=round(60 / float(np.median([s["p"] for s in songs])), 1), clean_distinct_chords_median=float(np.median(distinct)),
               planner=config.PASAN.name, planner_sha256=sha(config.PASAN), refiner_sha256=sha(config.RAHUL), failed=failed, same_as_clean={c: {m: ci(v) for m, v in d.items()} for c, d in res.items()}, per_song=res, seconds=round(time.time() - t0, 1))
    OUT.write_text(json.dumps(out, indent=1), "utf-8")
    print({k: out[k] for k in ("songs", "files_tried", "median_bpm", "clean_distinct_chords_median", "failed", "seconds")})
    for c, d in sorted(out["same_as_clean"].items(), key=lambda x: x[1]["planner"][0]): print(f"{c:16}", d)


if __name__ == "__main__": main()
