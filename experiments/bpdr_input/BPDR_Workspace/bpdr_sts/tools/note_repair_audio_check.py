"""End-to-end audio check: real pipeline output, measured with librosa pYIN (the pipeline itself uses Praat)."""
import sys, json, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from note_repair_eval import true_key, degrade, errs, ref_notes, SCEN, H
V = ROOT.parent / "datasets/vocadito"; OUT = ROOT / "results/note_repair/samples"
SAVE = {"vocadito_1", "vocadito_13", "vocadito_25", "vocadito_37"}
def pyin(x, sr):
    import librosa
    y = librosa.resample(x, orig_sr=sr, target_sr=16000); f, v, _ = librosa.pyin(y, fmin=65, fmax=880, sr=16000, frame_length=1024, hop_length=160)
    t = np.arange(len(f)) * .01; ok = v & np.isfinite(f); return t, np.where(ok, 1200 * np.log2(np.where(ok, f, 440) / 440), np.nan), ok
def one(a):
    import torch; torch.set_num_threads(1)
    from bpdr_sts.decomposition import extract_f0_independent
    from bpdr_sts.note_repair import apply_correction
    from bpdr_sts.pipeline import process_vocal_file
    kind, k = a
    if kind == "hum_real":
        x, sr = sf.read(H / f"audio/{k}.wav", dtype="float32"); notes, _ = ref_notes(k)
    else:
        x, sr = sf.read(V / f"Audio/{k}.wav", dtype="float32", frames=44100 * 12)
        N = np.loadtxt(V / f"Annotations/Notes/{k}_notesA1.csv", delimiter=","); notes = [(s, s + d, 1200 * np.log2(h / 440)) for s, h, d in N if s + d < 12 and d >= .08]
    x = x.mean(1) if x.ndim > 1 else x
    if len(notes) < 4: return None
    if kind != "hum_real" and kind != "words_original":
        t, f, v, _ = extract_f0_independent(x, sr); c = np.where(v, 0., np.nan)
        d = degrade(t, np.zeros(len(t)), v, notes, SCEN[kind.split("_")[1]], np.random.default_rng([339, *k.encode()])); x = apply_correction(x, sr, t, d)
    res = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); sf.write(td / "in.wav", x, sr, subtype="PCM_24"); wavs = {"input": x}; st = {}
        for name, intent in (("old_pipeline", "auto"), ("note_repair", "singing"), ("note_repair_known_key", "singing")):
            r = process_vocal_file(td / "in.wav", td / name, intent=intent, key_hint=true_key(notes) if name.endswith("known_key") else None, enable_preprocess=False, max_s=30); st[name] = r["status"]
            wavs[name] = sf.read(r["accepted_audio"], dtype="float32")[0] if r["accepted_audio"] else None
        for n, y in wavs.items():
            if y is None or abs(len(y) - len(x)) > .02 * len(x): res[n] = None; continue   # old Mode 3 changes timing and tune
            e = errs(*pyin(y, sr), notes); res[n] = e.tolist()
        if k in SAVE and kind == "words_bad":
            OUT.mkdir(parents=True, exist_ok=True)
            for n, y in wavs.items():
                if y is not None: sf.write(OUT / f"{k}_{n}.wav", y, sr, subtype="PCM_24")
    return kind, k, st, res
if __name__ == "__main__":
    voc = [f"vocadito_{i}" for i in range(1, 41, 3)]
    hum = sorted(p.name[:-8] for p in (H / "analysis").glob("M02*.ref.npz"))[::8]
    jobs = [(s, k) for s in ("words_original", "words_mild", "words_bad") for k in voc] + [("hum_real", k) for k in hum]
    with ProcessPoolExecutor(4) as ex: R = [r for r in ex.map(one, jobs) if r]
    import collections; T = {}
    for kind in dict.fromkeys(j[0] for j in jobs):
        q = [r for r in R if r[0] == kind]; T[kind] = {"clips": len(q), "old_routes": dict(collections.Counter(r[2]["old_pipeline"] for r in q)), "new_routes": dict(collections.Counter(r[2]["note_repair"] for r in q))}
        for m in ("input", "old_pipeline", "note_repair", "note_repair_known_key"):
            both = [(np.array(r[3]["input"]), np.array(r[3][m])) for r in q if r[3][m] is not None]
            a = np.concatenate([b[0] for b in both]); e = np.concatenate([b[1] for b in both]); g = np.isfinite(a) & np.isfinite(e); a, e = np.abs(a[g]), np.abs(e[g])
            T[kind][m] = dict(clips=len(both), notes=int(g.sum()), right_note=round(float(np.mean(e < 50)), 3), input_right_on_same_clips=round(float(np.mean(a < 50)), 3), good_notes_broken=round(float(np.mean(e[a < 50] >= 50)), 3))
    (ROOT / "results/note_repair/audio_check.json").write_text(json.dumps(T, indent=1)); [print(k, m, x) for k, d in T.items() for m, x in d.items()]
