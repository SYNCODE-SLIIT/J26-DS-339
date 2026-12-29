"""Prepares recordings for the Hum Reader and keeps them in results/reader/clips. Can be run again when more recordings have arrived. python tools/reader_data.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import json, reader_labels as L
OUT = R / "results/reader/clips"; SPLIT = json.loads((R / "results/one_tune/split.json").read_text()); WHO = ("F01", "F02", "F03", "F04", "F05", "M01")
def one(k):
    import soundfile as sf
    from bpdr_sts.decomposition import extract_f0_independent as F
    from bpdr_sts.note_repair import frame_energy_db
    from bpdr_sts import hum_reader as H
    from bpdr_sts.full_speed import full_speed; full_speed()
    p = OUT / f"{k}.npz"
    if p.is_file(): return 1
    T = L.truth(k)
    if T is None: return 0
    try: x, sr = sf.read(L.audio(k), dtype="float32", always_2d=True)
    except Exception: return 0
    x = x[:, int(np.argmax((x ** 2).mean(0)))]; t, f, v = F(x, sr)[:3]
    if np.sum(v) < 50 or T[-1, 0] > len(x) / sr: return 0
    q = p.with_suffix(".tmp.npz"); np.savez(q, x=H.features(x, sr, t, f, v).astype(np.float16), t=t.astype(np.float32), f=np.nan_to_num(f).astype(np.float32), v=v, e=frame_energy_db(x, sr, t).astype(np.float32), T=T); q.replace(p); return 1
def songs(part): return set(SPLIT[part])
def ready(part): s = songs(part); return sorted(p.stem for p in OUT.glob("*.npz") if ".tmp" not in p.name and p.stem.split("_")[1] in s)
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); ks = sorted(p.stem for i in (1, 2) for p in (R.parent / f"datasets/humtrans_r{i}/audio").glob("*.wav") if p.stem[:3] in WHO and p.stem.split("_")[1] in songs("train") | songs("dev") and p.stem in L.names())
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex: r = list(ex.map(one, ks, chunksize=4))
    print("asked", len(ks), "ready", sum(r), {p: len(ready(p)) for p in ("train", "dev")})
