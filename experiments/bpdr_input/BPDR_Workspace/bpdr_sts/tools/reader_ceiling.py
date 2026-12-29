"""How much can a repaired voice help Vishwa's FIXED note reader? Rules in PLAN.md (COMPONENT 1 INSIDE ITS OWN AREA).
Vishwa's code is only imported and run, never changed.  python tools/reader_ceiling.py PART OF | all"""
import json, sys, tempfile, time
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; REPO = R.parents[3]; sys.path[:0] = [str(R / "src"), str(R / "tools"), str(REPO / "src")]
VOC = R.parent / "datasets/vocadito"; O = R / "results/reader_loop"; F_S = .005
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching as match

def reader(x, sr):
    """Vishwa's analyze_vocal, as the shared demo calls it. Rows: start, length, whole semitone"""
    from melody_understanding.pipeline import analyze_vocal
    with tempfile.TemporaryDirectory() as d: p = Path(d) / "accepted.wav"; sf.write(p, x, sr, subtype="PCM_16"); r = analyze_vocal(p, trim=False)[0]
    return np.array([[n["onset_s"], n["duration_s"], n["pitch_midi"]] for n in r["notes"]]).reshape(-1, 3)

def f1(a, b, tol=.05, pitch=True):
    if not len(a) or not len(b): return 0.
    ok = np.abs(a[:, None, 0] - b[None, :, 0]) <= tol
    if pitch: ok &= a[:, None, 2] == b[None, :, 2]
    return 200 * (match(csr_matrix(ok.astype(int)), perm_type="column") >= 0).sum() / (len(a) + len(b))

def offset(m, w): return -float(np.angle((w * np.exp(2j * np.pi * m)).sum()) / (2 * np.pi))       # semitones to add to reach standard pitch
def labels(n, end):
    out = []
    for a in ("A1", "A2"): q = np.loadtxt(VOC / f"Annotations/Notes/vocadito_{n}_notes{a}.csv", delimiter=",", ndmin=2); q = q[q[:, 0] + q[:, 2] / 2 < end]; out.append(np.c_[q[:, 0], q[:, 2], 12 * np.log2(q[:, 1] / 440) + 69])
    return out

class Voice:
    """taken apart once by WORLD (a tool by others), put together again with another pitch line; same length"""
    def __init__(s, x, sr):
        import pyworld as pw
        from bpdr_sts.decomposition import extract_f0_independent
        s.x, s.sr = np.ascontiguousarray(np.asarray(x, np.float64)), sr; s.t, s.f, v = extract_f0_independent(np.asarray(x, np.float32), sr)[:3]; s.v = np.asarray(v, bool) & np.isfinite(s.f) & (np.nan_to_num(s.f) > 0); s.tp = np.arange(int(len(x) / sr / F_S) + 1) * F_S; near = np.interp(s.tp, s.t, s.v.astype(float)) > .5; s.f0 = np.where(near, np.interp(s.tp, s.t[s.v], s.f[s.v]), 0.); s.sp, s.ap = pw.cheaptrick(s.x, s.f0, s.tp, sr), pw.d4c(s.x, s.f0, s.tp, sr); s.m = np.where(near, 12 * np.log2(np.maximum(s.f0, 1) / 440) + 69, np.nan)
    def make(s, m):
        import pyworld as pw
        y = pw.synthesize(np.where(np.isfinite(m), 440 * 2 ** ((np.nan_to_num(m) - 69) / 12), 0.), s.sp, s.ap, s.sr, F_S * 1000); return np.pad(y, (0, max(0, len(s.x) - len(y))))[: len(s.x)]
def flat(m, tp, N, tune):
    """each note (start, length, whole semitone) is held exactly; everything else only moves to standard pitch"""
    y = m + tune
    for a, d, q in N: k = (tp >= a) & (tp < a + d) & np.isfinite(m); y[k] = q
    return y
def snap(m, tune):
    """simple autotune: smoothed pitch rounded to the nearest semitone, natural fast movement removed"""
    y = m + tune; out = y.copy(); ok = np.isfinite(y); i = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
    for a, b in zip(i[::2], i[1::2]): w = min(31, b - a); s = np.convolve(np.pad(y[a:b], (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, "valid"); out[a:b] = np.round(s)
    return out

def work(n):
    from song_key import finders, read
    import torch, race_finder as RF
    torch.set_num_threads(1); x, sr = sf.read(VOC / f"Audio/vocadito_{n}.wav"); x = (x if x.ndim == 1 else x.mean(1))[: 20 * sr]; end = len(x) / sr; L = labels(n, end); V = Voice(x, sr); w = np.concatenate([l[:, 1] for l in L]); tune = offset(np.concatenate([l[:, 2] for l in L]), w)
    global _F
    try: _F
    except NameError: _F = finders()
    N = [q for q in read(*_F, RF.clip(n))[0] if q["on"] < end]; c = np.array([q["cents"] for q in N]) / 100 + 69; d = np.array([q["off"] - q["on"] for q in N]); own = offset(c, np.minimum(d, 1)); ours = np.c_[[q["on"] for q in N], d, np.round(c + own)]
    A = L[0].copy(); A[:, 2] = np.round(A[:, 2] + tune); same = dict(original=x, rebuilt=V.make(V.m), retuned=V.make(V.m + own), snapped=V.make(snap(V.m, own)), **{"flat to TRUE notes": V.make(flat(V.m, V.tp, A, tune)), "flat to our notes": V.make(flat(V.m, V.tp, ours, own))}); row = dict(n=n, tune=tune, own=own, labels=[l.tolist() for l in L], ours=ours.tolist(), read={})
    for k, y in same.items(): row["read"][k] = reader(y / max(1, np.abs(y).max() / .95), sr).tolist()
    (O / f"voc_{n}.json").write_text(json.dumps(row)); return row
def judge(row, notes):
    """F1 with pitch (labels at standard pitch or at the singer's own pitch, the better one), and F1 of starts only"""
    a = np.array(notes).reshape(-1, 3); L = [np.array(l) for l in row["labels"]]; s = lambda add: np.mean([f1(a, np.c_[l[:, :2], np.round(l[:, 2] + add)]) for l in L]); return max(s(row["tune"]), s(0.)), float(np.mean([f1(a, l, pitch=False) for l in L]))
def report():
    import csv
    who = {int(r["track_id"]): r["singer_id"] for r in csv.DictReader(open(VOC / "vocadito_metadata.csv"))}; Q = [json.loads(p.read_text()) for p in sorted(O.glob("voc_*.json"))]; g = np.array([who[r["n"]] for r in Q]); u = np.unique(g); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); S = {k: np.array([judge(r, r["read"][k]) for r in Q]) for k in Q[0]["read"]}; S["our notes themselves"] = np.array([judge(r, r["ours"]) for r in Q]); by = lambda v: np.array([v[g == q].mean() for q in u]); print(len(Q), "recordings,", len(u), "singers (each singer counts the same)")
    for k, v in S.items(): d = by(v[:, 0]) - by(S["original"][:, 0]); print(f"{k:22s} start+pitch {by(v[:, 0]).mean():5.1f}  starts {by(v[:, 1]).mean():5.1f}  gain {d.mean():+5.1f}", np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1), "notes read", round(np.mean([len(r["read"].get(k, r["ours"])) for r in Q]), 1), "| labels", round(np.mean([len(r["labels"][0]) for r in Q]), 1))
if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "all": report()
    else:
        for n in range(1, 41)[int(sys.argv[1])::int(sys.argv[2])]:
            if not (O / f"voc_{n}.json").is_file(): t = time.time(); work(n); print(n, round(time.time() - t, 1), "s", flush=True)
