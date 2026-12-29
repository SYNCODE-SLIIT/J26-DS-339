"""Before and after examples of the studio voice, and measured checks. python tools/before_after.py  -> results/studio_voice/"""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
import serve_review as S, reader_data as RD, reader_labels as L
from bpdr_sts import reader_app as A, studio_voice as V
from bpdr_sts.decomposition import extract_f0_independent as F0
from bpdr_sts.full_speed import full_speed
from bpdr_sts.note_repair import apply_correction, frame_energy_db
O = RD.R / "results/studio_voice"; VOC = next((RD.R.parent / "datasets/vocadito").rglob("vocadito_1.wav")).parent

def check(m, sr):
    """share of sung time within 20 cents of the wanted note (after the first 80 ms of each note), and sudden jumps in the sound"""
    t, f, v = F0(m["voice"], sr)[:3]; q = m["target"]; e = []
    for a, z, k in zip(q["start"], q["end"], q["midi"]): i = (t > a + .08) & (t < z - .05) & np.asarray(v, bool); e += list(1200 * np.log2(np.asarray(f)[i] / 440) - 100 * (k - 69))
    e = np.array(e); d = np.abs(np.diff(m["voice"])); return dict(in_tune_20c=round(100 * float((np.abs(e) <= 20).mean()), 1), in_tune_40c=round(100 * float((np.abs(e) <= 40).mean()), 1), octave_slips=round(100 * float((np.abs(e) > 600).mean()), 1), biggest_jump=round(float(d.max() / np.percentile(d, 99.9)), 1))

def before(m, N, t, f, v):
    """the same measure on the recording itself, against the same wanted notes"""
    e = np.concatenate([1200 * np.log2(np.asarray(f)[i] / 440) - 100 * (k - 69) for q, k in zip(N, m["target"]["midi"]) for i in [(t > q["on"] + .08) & (t < q["off"] - .05) & np.asarray(v, bool)]]); return dict(in_tune_20c=round(100 * float((np.abs(e) <= 20).mean()), 1), in_tune_40c=round(100 * float((np.abs(e) <= 40).mean()), 1))

if __name__ == "__main__":
    full_speed(); O.mkdir(parents=True, exist_ok=True); R = A.load(); dev = [k for k in RD.ready("dev") if L.steady(k)]; f, m = [k for k in dev if k[0] == "F"], [k for k in dev if k[0] == "M"]
    jobs = [("1_hum_woman", L.audio(f[2]), 0), ("2_hum_man", L.audio(m[1]), 0), ("3_hum_made_bad", L.audio(f[5]), 1), ("4_singing_a", VOC / "vocadito_13.wav", 0), ("5_singing_b", VOC / "vocadito_3.wav", 0)]; out = []
    for name, p, worse in jobs:
        x, sr, t, f0, v = S._load_voice(p, "sing")
        if worse:                                                      # a real hum with computer-made pitch mistakes
            db = frame_energy_db(x, sr, t); N = R.notes(x, sr, t, f0, v, db); rng = np.random.default_rng(4); c = np.zeros(len(t))
            for q in N: c[(t >= q["on"]) & (t < q["off"])] = rng.normal(0, 85)
            x = apply_correction(x, sr, t, V.smooth(c + np.linspace(-60, 60, len(t)), 5)); t, f0, v = F0(x, sr)[:3]
        a = time.time(); db = frame_energy_db(x, sr, t); N = R.notes(x, sr, t, f0, v, db); g = R.judge(N); k, b = g["keys"][0], g["beats"][0]; q = V.polish(x, sr, t, f0, v, N, (k["key_pc"], k["mode"]), (b["tempo_bpm"], b["first_beat_s"])); s = time.time() - a
        sf.write(O / f"{name}_before.wav", x, sr, subtype="PCM_16"); sf.write(O / f"{name}_after.wav", q["song"], sr, subtype="PCM_16"); sf.write(O / f"{name}_voice_only.wav", q["voice"], sr, subtype="PCM_16")
        o = dict(name=name, source=Path(p).name, sr=sr, seconds=round(s, 1), length_s=round(len(x) / sr, 1), notes=q["notes"], key=f"{q['key_pc']} {q['mode']}", sure=g["sure_key"], tempo=q["tempo_bpm"], moved_cents_median=round(float(np.median(q["moved_cents"]))), moved_ms_median=round(float(np.median(q["moved_ms"]))), moved_ms_max=round(float(q["moved_ms"].max())), **check(q, sr), before=before(q, N, t, f0, v)); out.append(o); print(o, flush=True)
    (O / "examples.json").write_text(json.dumps(out, indent=1))
