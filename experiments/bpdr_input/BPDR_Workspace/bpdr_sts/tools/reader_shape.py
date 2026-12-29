"""Loudness shaping for a FIXED note reader: rules in PLAN.md. Never changes pitch, timing or length.
python tools/reader_shape.py PART OF | all"""
from reader_ceiling import *
BEFORE, AFTER, DB_B, DB_A, ROUNDS, NEAR = .09, .07, 18., 12., 4, .25
def gain(k, on, n, sr):
    """k: one knob for each note change, -1..1. Below 0: softer just before; above 0: softer just after. Returns the gain for each sample"""
    t = np.arange(int(n / sr / .002) + 2) * .002; g = np.zeros(len(t))
    for v, s in zip(k, on):
        if v: a, b, d = (s - BEFORE, s, DB_B) if v < 0 else (s, s + AFTER, DB_A); g = np.minimum(g, -d * abs(v) * np.clip(np.minimum((t - a + .01) / .02, (b - t + .01) / .02), 0, 1))
    return 10 ** (np.interp(np.arange(n) / sr, t, g) / 20)
def errors(notes, T):
    """how late (+) or early (-) the reader starts each wanted note; 1 s when it is not there"""
    e = np.ones(len(T))
    for i, (s, _, q) in enumerate(T):
        j = np.flatnonzero((np.abs(notes[:, 0] - s) < NEAR) & (np.abs(notes[:, 2] - q) <= .8)) if len(notes) else []
        if len(j): d = notes[j, 0] - s; e[i] = d[np.argmin(np.abs(d))]
    return e
def agree(notes, T): return float(np.mean(np.abs(errors(notes, T)) <= .05))
def shape(x, sr, T, first=None, rounds=ROUNDS):
    """T: wanted notes (start, length, sung pitch). Returns the sound, the knobs and what the reader now reads"""
    first = reader(x, sr) if first is None else first; k = np.zeros(len(T)); e0 = errors(first, T); best, kb, e = np.abs(e0), k.copy(), e0
    for _ in range(rounds):
        k = np.where(np.abs(e) < 1, np.clip(k - .7 * np.where(np.abs(e) > .015, e, 0) / .06, -1, 1), kb); now = reader(x * gain(k, T[:, 0], len(x), sr), sr); e = errors(now, T); up = np.abs(e) < best; best, kb = np.where(up, np.abs(e), best), np.where(up, k, kb)
    kb[np.abs(e0) - best < .01] = 0; y = x * gain(kb, T[:, 0], len(x), sr); now = reader(y, sr)
    worse = np.abs(errors(now, T)) > np.abs(e0) + .005
    if worse.any(): kb[worse] = 0; y = x * gain(kb, T[:, 0], len(x), sr); now = reader(y, sr)
    return (y, kb, now) if agree(now, T) > agree(first, T) else (x, kb * 0, first)
def even(x, sr):
    e = np.sqrt(np.convolve(x ** 2, np.ones(int(.1 * sr)) / int(.1 * sr), "same")); m = np.quantile(e, .9); return x * np.clip(m / np.maximum(e, 1e-6), 0, 4) * (e > m / 30)
def work(n):
    x, sr = sf.read(VOC / f"Audio/vocadito_{n}.wav"); x = (x if x.ndim == 1 else x.mean(1))[: 20 * sr]; x = x / max(1, np.abs(x).max() / .95); c = json.loads((O / f"voc_{n}.json").read_text()); T = np.array(c["ours"]).reshape(-1, 3); T[:, 2] -= c["own"]; first = np.array(c["read"]["original"]).reshape(-1, 3); y, k, now = shape(x, sr, T, first); read = {"original": first, "loudness, our notes": now}; rng = np.random.default_rng(n)
    read["same edits, wrong places"] = reader(x * gain(rng.permutation(k), T[:, 0], len(x), sr), sr); e = errors(first, T); one = np.where(np.abs(e) < 1, -np.sign(e) * .5 * (np.abs(e) > .025), 0); read["one fixed edit, no loop"] = reader(x * gain(one, T[:, 0], len(x), sr), sr); v = even(x, sr); read["evened loudness"] = reader(v / max(1, np.abs(v).max() / .95), sr); read["loudness, human list 1"] = shape(x, sr, np.array(c["labels"][0]), first)[2]; g = 20 * np.log10(gain(k, T[:, 0], len(x), sr)); out = {q: np.asarray(z).tolist() for q, z in read.items()}
    out["pitch flat to our notes"] = c["read"]["flat to our notes"]; (O / f"shape_{n}.json").write_text(json.dumps(dict(n=n, tune=c["tune"], labels=c["labels"], read=out, k=k.tolist(), on=T[:, 0].tolist(), touched=float((g < -1).mean()), edits=int((k != 0).sum()), notes=len(T))))
def hits(row, notes, l, add):
    a = np.array(notes).reshape(-1, 3); l = np.array(l); ok = (np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == np.round(l[None, :, 2] + add)); m = match(csr_matrix(ok.astype(int)), perm_type="row"); return m >= 0
def report():
    import csv
    who = {int(r["track_id"]): r["singer_id"] for r in csv.DictReader(open(VOC / "vocadito_metadata.csv"))}; Q = [json.loads(p.read_text()) for p in sorted(O.glob("shape_*.json"))]; g = np.array([who[r["n"]] for r in Q]); u = np.unique(g); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); by = lambda v: np.array([np.asarray(v)[g == q].mean() for q in u]); base = by([judge(r, r["read"]["original"])[0] for r in Q]); print(len(Q), "recordings,", len(u), "singers |", sum(r["edits"] for r in Q), "edits on", sum(r["notes"] for r in Q), "notes, part of the sound changed %.1f%%" % (100 * np.mean([r["touched"] for r in Q])))
    for k in Q[0]["read"]:
        two = k.endswith("list 1"); sc = lambda r, z: judge(dict(r, labels=r["labels"][1:]) if two else r, z); v = by([sc(r, r["read"][k])[0] for r in Q]); b = by([sc(r, r["read"]["original"])[0] for r in Q]) if two else base; d = v - b; h = w = 0
        for r in Q:
            for l in r["labels"][1:] if two else r["labels"]: A, B = hits(r, r["read"]["original"], l, r["tune"]), hits(r, r["read"][k], l, r["tune"]); h += (B & ~A).sum(); w += (A & ~B).sum()
        print(f"{k:26s} start+pitch {v.mean():5.1f}  starts {by([sc(r, r['read'][k])[1] for r in Q]).mean():5.1f}  gain {d.mean():+5.1f}", np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1), f"singers up/down {(d > 0).sum()}/{(d < 0).sum()}  notes helped/harmed {h}/{w}")
if __name__ == "__main__":
    if sys.argv[1] == "all": report()
    else:
        for n in range(1, 41)[int(sys.argv[1])::int(sys.argv[2])]:
            if (O / f"voc_{n}.json").is_file() and not (O / f"shape_{n}.json").is_file(): t = time.time(); work(n); print(n, round(time.time() - t, 1), "s", flush=True)
