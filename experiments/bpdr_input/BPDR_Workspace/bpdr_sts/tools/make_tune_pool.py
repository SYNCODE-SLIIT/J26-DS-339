"""Make the big training set once, on several cores (the rule method's opinion is slow to compute). python tools/make_tune_pool.py NAME [examples]"""
import json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
OUT = R / "results/one_tune"
def part(a):
    import torch; torch.set_num_threads(1)
    from bpdr_sts import one_tune_data as D; from train_one_tune import full_speed
    full_speed(); folder, i, n = a; m = pickle.loads((folder / "maker.pkl").read_bytes()); D.HINTS = True; r = np.random.default_rng([339, i]); L = [m.one(r) for _ in range(n)]; (folder / f"part_{i:02d}.pkl").write_bytes(pickle.dumps(L)); return len(L)
if __name__ == "__main__":
    from bpdr_sts import one_tune_data as D
    f = OUT / sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 72000
    if list(f.glob("part_*.pkl")): sys.exit("This pool exists already.")
    f.mkdir(parents=True, exist_ok=True); t0 = time.time(); T = D.load_tunes(); S = D.split_songs(T); m, info = D.training_maker(T, S); (f / "maker.pkl").write_bytes(pickle.dumps(m)); (f / "about.json").write_text(json.dumps(info, indent=1)); print({k: v if k != "copies_removed" else {a: (len(b) if isinstance(b, list) else b) for a, b in v.items()} for k, v in info.items()}, round(time.time() - t0), "s", flush=True)
    with ProcessPoolExecutor(9) as ex:
        for i, _ in enumerate(ex.map(part, [(f, i, n // 36) for i in range(36)])): print("part", i + 1, "of 36", round((time.time() - t0) / 60, 1), "min", flush=True)
