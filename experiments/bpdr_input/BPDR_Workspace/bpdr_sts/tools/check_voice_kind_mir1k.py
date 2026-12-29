"""Test the frozen recogniser on MIR-1K: 110 songs sung and read by the same mostly untrained people. Nothing here is used for training. python tools/check_voice_kind_mir1k.py"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); D = R.parent / "datasets/mir_1k/files/MIR-1K"
def one(a):
    from bpdr_sts import voice_kind as V; from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    p, kind = a; i = sf.info(p); n = int(9 * i.samplerate); x, sr = sf.read(p, start=max(0, int((i.frames - n) * .4)), frames=n, dtype="float32"); x = x if x.ndim == 1 else x[:, 1]      # right channel = voice
    if np.abs(x).max() < .003: return None
    x, _ = pre(x, sr); t, f, v = F(x, sr)[:3]; r = V.tell(x, sr, t, f, v); return p.stem.split("_")[0], kind, r["kind"], r["sure"], V.windows(x, sr, t, f, v)[1]
if __name__ == "__main__":
    J = [(p, k) for d, k in (("LyricsWav", "speech"), ("UndividedWavfile", "singing")) for p in sorted((D / d).glob("*.wav"))]
    with ProcessPoolExecutor(9) as ex: X = [x for x in ex.map(one, J, chunksize=3) if x]
    import pickle; (R / "results/voice_kind").mkdir(exist_ok=True); pickle.dump(X, open(R / "results/voice_kind/mir1k.pkl", "wb")); out = {}
    for k in ("speech", "singing"):
        q = [x for x in X if x[1] == k]; out[k] = dict(clips=len(q), people=len({x[0] for x in q}), answers={a: sum(x[2] == a for x in q) for a in ("speech", "humming", "singing", None)}, speech_or_tune_right=round(100 * float(np.mean([(x[2] == "speech") == (k == "speech") for x in q])), 1))
    s = [(x[3], (x[2] == "speech") == (x[1] == "speech")) for x in X]; out["when at least 80% sure"] = (sum(a >= .8 for a, _ in s), round(100 * float(np.mean([b for a, b in s if a >= .8] or [0])), 1))
    (R / "results/voice_kind/mir1k_first_test.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
