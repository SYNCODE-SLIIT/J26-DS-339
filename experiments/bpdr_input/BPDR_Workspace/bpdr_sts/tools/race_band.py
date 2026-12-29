"""Words or telephone sound? Today's finder on Vocadito singing: full sound, and the same clips cut to telephone quality. python tools/race_band.py"""
import csv, json, sys
import numpy as np, soundfile as sf
from pathlib import Path
from scipy.signal import resample_poly
from bpdr_sts.full_speed import full_speed; full_speed()
import torch; torch.set_num_threads(3)
from bpdr_sts import reader_app as A, hum_reader as H
from bpdr_sts.hum_tune import hum_notes
from bpdr_sts.decomposition import extract_f0_independent
from bpdr_sts.note_repair import frame_energy_db
V = Path(__file__).resolve().parents[2] / "datasets/vocadito"; R = A.load(); O = []
def pair(a, b, tol): 
    b = list(b); h = 0
    for x in a:
        if b and min(abs(np.array(b) - x)) <= tol: b.pop(int(np.argmin(abs(np.array(b) - x)))); h += 1
    return h
if __name__ == "__main__":
    for p in sorted((V / "Audio").glob("*.wav")):
        x, sr = sf.read(p, dtype="float32"); x = (x if x.ndim == 1 else x.mean(1))[:20 * sr]; n = p.stem.split("_")[1]; T = np.array([[float(q) for q in l] for l in csv.reader(open(V / f"Annotations/Notes/{p.stem}_notesA1.csv"))]); T = T[T[:, 0] < 19.8]; r = dict(n=n)
        x8 = resample_poly(x, 8000 // 100, sr // 100).astype(np.float32) if sr % 100 == 0 else None
        for name, y, s in (("full", x, sr), ("phone", x8, 8000)):
            t, f, v = extract_f0_independent(y, s)[:3]; db = frame_energy_db(y, s, t)
            for m, N in (("finder", R.notes(y, s, t, f, v, db)), ("rules", hum_notes(t, f, v, db))):
                on = [q["on"] for q in N]; r[f"{name} {m}"] = dict(h=pair(T[:, 0], on, .15), h50=pair(T[:, 0], on, .05), found=len(on), true=len(T), quiet=float(np.mean([not any(q["on"] <= z < q["off"] for q in N) for a, d in zip(T[:, 0], T[:, -1]) for z in np.arange(a, a + d, .05)])))
        O.append(r)
    (Path(__file__).resolve().parents[1] / "results/race/band.json").write_text(json.dumps(O))
    for k in ("full finder", "phone finder", "full rules", "phone rules"):
        q = [r[k] for r in O]; S = lambda z: sum(x[z] for x in q); print(f"{k:13s} starts found {100 * S('h') / S('true'):.1f}% (50 ms {100 * S('h50') / S('true'):.1f}) | right among found {100 * S('h') / S('found'):.1f}% | sung time with no note {100 * np.mean([x['quiet'] for x in q]):.1f}% | {S('found')} notes for {S('true')}")
