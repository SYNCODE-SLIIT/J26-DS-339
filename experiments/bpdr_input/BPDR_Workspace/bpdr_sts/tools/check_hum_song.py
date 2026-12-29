"""Real words + real humming -> three songs. Checks that every sung voice follows its own score, and saves listening files."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); W = R.parent; S = R / "results/hum_tune/samples"
A = W / "datasets/humtrans_r1/audio"; SP = R / "results/song_maker/samples"
PAIRS = [("example_words", SP / "speech_example_input.wav", W / "results/studio/examples/clean_hum.wav"), ("test_words", SP / "nus_test_input.wav", A / "F01_0002_0001_1.wav"), ("example_words_2", SP / "speech_example_input.wav", A / "F01_0010_0001_1.wav")]
def job(p):
    import torch; torch.set_num_threads(1)
    from bpdr_sts.decomposition import extract_disentangled_prosody, extract_f0_independent; from bpdr_sts.note_repair import frame_energy_db; from bpdr_sts import hum_tune as H
    name, a, b = p; t0 = time.time(); load = lambda f: (lambda x, sr: (x if x.ndim == 1 else x.mean(1), sr))(*sf.read(f, dtype="float32")); x, sr = load(a); y, r = load(b); y = y[:20 * r]
    t, f, v, _ = extract_f0_independent(x, sr); d = extract_disentangled_prosody(x, sr, t, f, v); w = H.Words(x, sr, t, f, v, d["spans"], d["speaker_median_hz"]); t1 = time.time()
    th, fh, vh, _ = extract_f0_independent(y, r); tune = H.read_hum(H.hum_notes(th, fh, vh, frame_energy_db(y, r, th))); t2 = time.time(); S.mkdir(parents=True, exist_ok=True); sf.write(S / f"{name}_words.wav", x, sr); sf.write(S / f"{name}_hum.wav", y, r); out = []
    for k in H.KINDS:
        t3 = time.time(); m = H.render(w, tune, k); z = m["score"]; t4 = time.time(); sf.write(S / f"{name}_{k}.wav", m["song"], sr); tt, ff, vv, _ = extract_f0_independent(m["voice"], sr); mm = 69 + 12 * np.log2(np.where(vv & (ff > 0), ff, 440) / 440); ok = []
        for n in z["notes"]:
            st = [(n["onset_s"], n["midi"]), *n["steps"]]; en = [q[0] for q in st[1:]] + [n["onset_s"] + n["duration_s"]]
            for (s0, mi), e0 in zip(st, en):
                q = (tt > s0 + .06) & (tt < s0 + .8 * (e0 - s0)) & vv
                if q.sum() >= 3: ok.append(abs(np.median(mm[q]) - mi) < .5)
        ns = [n["duration_s"] for n in z["notes"]]; out.append(dict(pair=name, version=k, words=z["syllables"], hum_notes=z["hum_notes"], tune_repeats=z["tune_repeats"], word_repeats=z["word_repeats"], sung=len(z["notes"]), held_over_several=sum(bool(n["steps"]) for n in z["notes"]), shortest_s=round(min(ns), 2), notes_as_scored=round(float(np.mean(ok)), 3), checked=len(ok), bpm=z["tempo_bpm"], key=(z["tonic_pc"], z["mode"]), length_s=round(len(m["song"]) / sr, 1), words_s=round(t1 - t0, 1), hum_s=round(t2 - t1, 1), render_s=round(t4 - t3, 1), midi=[n["midi"] for n in z["tune"]][:20], chords=[(c["root_pc"], c["quality"]) for c in z["chords"]][:8]))
    return out
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: L = [r for q in ex.map(job, PAIRS) for r in q]
    (R / "results/hum_tune/song_check.json").write_text(json.dumps(L, indent=1)); [print(l) for l in L]
