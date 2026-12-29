"""Does the made song really follow its score? Compares the new mode with the old one on local speech clips. Saves listening files."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); OUT = R / "results/song_maker"; S = OUT / "samples"
CLIPS = {"nus_test": R / "results/phase4_v2_1/samples/test_0_raw_speech.wav", "speech_example": R.parent / "results/studio/examples/speech.wav"}
def job(a):
    import torch; torch.set_num_threads(1)
    from bpdr_sts.decomposition import extract_disentangled_prosody, extract_f0_independent; from bpdr_sts.song_maker import make_song
    name, style, seed = a; x, sr = sf.read(CLIPS[name], dtype="float32"); x = x if x.ndim == 1 else x.mean(1); t0 = time.time(); t, f, v, _ = extract_f0_independent(x, sr); p = extract_disentangled_prosody(x, sr, t, f, v)
    r = make_song(x, sr, t, f, v, p["spans"], p["speaker_median_hz"], style, seed); el = time.time() - t0; S.mkdir(parents=True, exist_ok=True); sf.write(S / f"{name}_{style}_voice.wav", r["voice"], sr); sf.write(S / f"{name}_{style}_song.wav", r["song"], sr); sf.write(S / f"{name}_input.wav", x, sr)
    t2, f2, v2, _ = extract_f0_independent(r["voice"], sr); m = 69 + 12 * np.log2(np.where(v2 & (f2 > 0), f2, 440) / 440); err = []; on = []
    hop = int(.005 * sr); e = np.array([np.sqrt(np.mean(r["voice"][i:i + 4 * hop] ** 2)) for i in range(0, len(r["voice"]) - 4 * hop, hop)])
    for k in r["score"]["notes"]:
        q = (t2 > k["onset_s"] + .08) & (t2 < k["onset_s"] + .8 * k["duration_s"]) & v2
        err.append(abs(np.median(m[q]) - k["midi"]) * 100 if q.sum() > 3 else np.nan)
    p2 = extract_disentangled_prosody(r["voice"], sr, t2, f2, v2)["spans"]; st = np.array([q.vowel_core_start_s for q in p2]); late = [float(st[np.argmin(np.abs(st - k["onset_s"]))] - k["onset_s"]) for k in r["score"]["notes"]]
    z = r["score"]; return dict(vowel_start_off_ms=round(1000 * float(np.median(np.abs(late)))), clip=name, style=style, notes=len(err), notes_right_within_50c=round(float(np.mean(np.array(err) < 50)), 3), no_pitch=int(np.isnan(err).sum()), median_err_cents=round(float(np.nanmedian(err)), 1), octave_wrong=int(np.sum(np.array(err) > 1100)), bpm=z["tempo_bpm"], key=(z["tonic_pc"], z["mode"]), bars=z["bars"], length_s=round(len(r["song"]) / sr, 1), sung=f"{z['syllables_sung']}/{z['syllables_found']}", range=(min(k["midi"] for k in z["notes"]), max(k["midi"] for k in z["notes"])), seconds=round(el, 1), semis=[k["midi"] - z["notes"][0]["midi"] for k in z["notes"]][:24])
def words(a):
    """Word error rate against what the recogniser hears in the plain speech. Lower is better; a rough guide only (two clips)."""
    import re, librosa; from faster_whisper import WhisperModel
    c, kinds = a; W = WhisperModel("base.en", device="cpu", compute_type="int8", local_files_only=True, cpu_threads=3)
    def hear(y, sr): return re.sub(r"[^a-z' ]", "", " ".join(g.text for g in W.transcribe(librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=16000), beam_size=5, condition_on_previous_text=False)[0]).lower()).split()
    def wer(a, b):
        d = np.arange(len(b) + 1)
        for i, u in enumerate(a, 1):
            q = d.copy(); d[0] = i
            for j, w in enumerate(b, 1): d[j] = min(q[j] + 1, d[j - 1] + 1, q[j - 1] + (u != w))
        return round(float(d[-1]) / max(1, len(a)), 2)
    x, sr = sf.read(S / f"{c}_input.wav", dtype="float32"); plain = hear(x, sr); o = {"plain_speech": " ".join(plain)}
    if "old_way" in kinds and not (S / f"{c}_old_way.wav").exists():
        import shutil, tempfile; from bpdr_sts.pipeline import process_vocal_file
        with tempfile.TemporaryDirectory() as d: shutil.copy(process_vocal_file(CLIPS[c], Path(d), intent="speaking")["accepted_audio"], S / f"{c}_old_way.wav")
    for k in kinds:
        y, r = sf.read(S / f"{c}_{k}.wav", dtype="float32"); h = hear(y, r); o[k] = [wer(plain, h), " ".join(h)]
    return c, o
if __name__ == "__main__":
    from bpdr_sts.song_maker import STYLES
    if sys.argv[1:] == ["words"]:
        out = {}
        with ProcessPoolExecutor(4) as ex:
            for c, o in ex.map(words, [(c, k) for c in CLIPS for k in (("old_way", "new_bright_voice"), ("twinkle_voice", "ode_voice"))]): out.setdefault(c, {}).update(o)
        (OUT / "words_check.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    else:
        with ProcessPoolExecutor(4) as ex: L = list(ex.map(job, [(c, s, 0) for c in CLIPS for s in STYLES]))
        OUT.mkdir(parents=True, exist_ok=True); (OUT / "score_check.json").write_text(json.dumps(L, indent=1)); [print({k: v for k, v in l.items() if k != "semis"}) for l in L]
