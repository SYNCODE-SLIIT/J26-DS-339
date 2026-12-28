"""Builds and caches the prepared corpora used by every experiment."""
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import DATA
from .dataset import eval_mask, prepare, split_of
from .keys import KeyModel
from .sources import freeze, load_hooktheory, load_old, norm


def _prep(job):
    return prepare(*job)


def build(force=False, workers=6):
    """To rebuild, run `python -m p5a.build` (worker processes need a real main module)."""
    out = DATA / "prepared.pkl"
    if out.exists() and not force:
        return pickle.loads(out.read_bytes())
    new, hook, old = freeze(), load_hooktheory(), load_old()
    held = [s for s in new if split_of(s["artist"]) != "train"]
    held_artists, held_titles = {norm(s["artist"]) for s in held}, {norm(s["title"]) for s in held}

    # Nothing that overlaps val/test artists or titles may influence keys, pretraining or training.
    clean = lambda s: norm(s["artist"]) not in held_artists and norm(s["title"]) not in held_titles
    hook = [h for h in hook if clean(h)]
    km = KeyModel(hook)
    D = {k: {"train": [], "val": [], "test": []} for k in ("vocal", "fill", "melkey")}
    jobs = []
    for s in new:
        sp = split_of(s["artist"])
        if sp == "train" and norm(s["title"]) in held_titles:
            continue
        key, s["margin"] = km.estimate(s)
        jobs.append(("vocal", sp, (s, key)))
        jobs.append(("fill", sp, (s, key, True)))
        # Melody-only key: the frame a real solo singer would get.
        jobs.append(("melkey", sp, (s, km.estimate(s, modulate=False, use_chords=False)[0])))
    D["hook"], D["old"] = {"train": [], "val": []}, {"train": [], "val": []}
    jobs += [("hook", "val" if h["split"] == "VALID" else "train", (h, h["key"])) for h in hook]
    jobs += [("old", o["split"], (o, o["key"])) for o in old]
    with ProcessPoolExecutor(workers) as ex:
        for (name, sp, _), p in zip(jobs, ex.map(_prep, (j[2] for j in jobs), chunksize=64)):
            D[name][sp].append(p)
    for name in D:
        for sp in D[name]:
            for i, p in enumerate(D[name][sp]):
                # All melody/key variants share the evaluation beats of the main vocal version.
                ref = D["vocal"][sp][i] if name in ("fill", "melkey") else p
                p["eval"] = eval_mask(ref) if name in ("vocal", "fill", "melkey") else p["y"] >= 0
    out.write_bytes(pickle.dumps(D))
    return D


if __name__ == "__main__":
    build(force=True)
