"""Hummed notes with the answer to "did the app write this note right?", for the Melody Evidence Model. Used by the gate and by training.

Right = within half a semitone of the intended note after removing one shift for the whole clip; a note with no label (known=False) is unknown and is never used.
Training conditions: the real hum, and two random strengths of computer-made mistakes. half_read is never made here for training.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import note_repair_eval as E
OUT = R / "results/evidence"; SPLIT = json.loads((R / "results/one_tune/split.json").read_text()); WHO = ("F01", "F02", "F03", "F04", "F05", "M01")
SIMPLE = ("margin", "off the note", "changed by song", "steady", "length", "voiced", "loud", "key sure", "steps around")


def clips(part):
    return [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] in WHO and k.split("_")[1] in set(SPLIT[part])]


def one(a):
    from bpdr_sts.hum_tune import HumError, hum_notes, read_hum
    from bpdr_sts.note_repair import decode_notes
    k, scens = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); out = []
    if len(ref) < 4: return out
    c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan); w = max(2, int(round(.1 / np.median(np.diff(t)))))
    for s in scens:
        if s.startswith("random"):
            rng = np.random.default_rng([77, int(s[-1]), *k.encode()]); q = rng.uniform(0, 1); u = lambda hi: hi * q * rng.uniform(.5, 1.3); sc = (u(110), u(120), u(45), u(120), u(180), 1.0)
        else:
            rng = np.random.default_rng([339, list(E.SCEN).index(s), *k.encode()]); sc = E.SCEN[s]
        c = c0 if sc is None else E.degrade(t, c0, v, ref, sc, rng); H = hum_notes(t, 440. * 2 ** (np.nan_to_num(c) / 1200), v, en)
        try: r = read_hum(H)
        except HumError: continue
        m = np.array([h["cents"] for h in H]); on = np.array([h["on"] for h in H]); off = np.array([h["off"] for h in H]); d = decode_notes(m, off - on, onsets_s=on); song = np.array([n["midi"] for n in r["versions"]["song"]]) - 69; e = np.full(len(H), np.nan)
        for i, h in enumerate(H):
            ov = [min(b, h["off"]) - max(x, h["on"]) for x, b, _ in ref]; j = int(np.argmax(ov))
            if ov[j] > 0: e[i] = 100 * song[i] - ref[j][2]
        known = np.isfinite(e)
        if known.sum() < 4: continue
        right = np.abs(e - np.nanmedian(e)) < 50; X = []; p = np.clip(r["key_probability"], 1e-4, 1 - 1e-4); loud = max(h["db"] for h in H)
        for i, h in enumerate(H):
            z = (t >= h["on"]) & (t < h["off"]); y = c[z]; g = np.abs(y[w:] - y[:-w]); g = g[np.isfinite(g)]; near = [abs(m[i] - m[j]) for j in (i - 1, i + 1) if 0 <= j < len(m)]
            X.append([min(float(d["margin"][i]), 12), abs(m[i] - d["expected_cents"][i]), abs(song[i] - d["semitones"][i]), np.mean(g < 30) if len(g) else 0, np.log(h["off"] - h["on"]), v[z].mean(), h["db"] - loud, np.log(p / (1 - p)), np.log(np.mean(near) + 20)])
        gt = np.arange(0, t[-1], .02); q = np.clip(np.searchsorted(t, gt), 0, len(t) - 1); out.append(dict(clip=k, song=k.split("_")[1], scen=s.rstrip("12"), on=on, off=off, X=np.array(X), right=right, known=known, c=np.where(v[q], c[q], np.nan), v=v[q], e=en[q]))
    return out


def load(part, scens):
    from concurrent.futures import ProcessPoolExecutor
    p = OUT / f"notes_{part}.pkl"
    if not p.is_file():
        with ProcessPoolExecutor(9) as ex: r = [x for q in ex.map(one, [(k, scens) for k in clips(part)], chunksize=4) for x in q]
        p.write_bytes(pickle.dumps(r))
    return pickle.loads(p.read_bytes())
