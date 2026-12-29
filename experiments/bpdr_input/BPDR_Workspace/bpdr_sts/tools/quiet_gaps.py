"""Design, building half and practice only: the handed-on file made silent where nobody sings. python tools/quiet_gaps.py run PART OF | score"""
import sys; from imitation_score import *; sys.path.insert(0, str(R.parent / "component1_v2")); from component1 import handover as H
from scipy.ndimage import binary_closing, binary_opening
O = OUT / "quiet"; O.mkdir(exist_ok=True); WAYS = dict(tight=(.03, .03), wide=(.12, .08))
def voice(x):
    """where somebody sings: a pitch above 65 Hz for at least 80 ms, not more than 40 dB below the loud parts. Holes under 60 ms are filled"""
    from component1.engine.decomposition import extract_f0_independent as F0; t, f, v = F0(x.astype(np.float32), H.SR)[:3]; h = np.median(np.diff(t)); n = int(h * H.SR); L = np.array([np.sqrt(np.mean(x[max(0, int(a * H.SR) - n): int(a * H.SR) + n] ** 2) + 1e-12) for a in t]); v = np.asarray(v, bool) & (np.nan_to_num(f) > 65); v &= L > np.percentile(L[v], 90) * .01 if v.any() else False
    return t, binary_opening(binary_closing(np.pad(v, 9), np.ones(round(.06 / h) | 1))[9:-9], np.ones(round(.08 / h) | 1))
def mute(y, t, v, a, b, fade=.015):
    g = np.zeros(len(y)); s = np.arange(len(y)) / H.SR; d = np.diff(np.r_[0, v.astype(int), 0])
    for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)): g = np.maximum(g, np.clip(np.minimum((s - t[i] + a + fade) / fade, (t[j - 1] + b + fade - s) / fade), 0, 1))
    return y * g
def jobs():
    L = [("imit", p.parent.parent.name, p.parent.parent / "input.wav", p) for p in sorted((OUT / "dev_files").glob("*/two/accepted.wav"))]
    for k in ("sung", "hum"): L += [(k, p.parent.parent.name, p.parent / "input.wav", p) for p in sorted((R / "results/noise_check24/files").glob(f"{k}_*_clean/old/accepted.wav"))]
    return L
def run(i, m):
    for kind, name, src, acc in jobs()[i::m]:
        f = O / f"{kind}_{name}.json"
        if f.is_file(): continue
        x = H._to_rate(*H._load(src)); y = H._load(acc)[0]; t, v = voice(x); o = dict(kind=kind, name=name, two=H.next_reader(y).tolist(), kept=float(v.mean()))
        for w, (a, b) in WAYS.items(): o[w] = H.next_reader(mute(y, t, v, a, b)).tolist(); o["raw_" + w] = H.next_reader(mute(x, t, v, a, b)).tolist() if kind == "imit" else None
        f.write_text(json.dumps(o))
def score():
    Z = {(q["kind"], q["name"]): q for q in (json.loads(p.read_text()) for p in O.glob("*.json"))}; Q = [dict(q, **{k: v for k, v in Z["imit", f"{q['who']}_{q['trial']}"].items() if k in WAYS or k[:4] == "raw_"}) for q in load("dev") if ("imit", f"{q['who']}_{q['trial']}") in Z]; show(Q, dict(raw="untouched", raw_tight="untouched, tight", raw_wide="untouched, wide", two="2.0", tight="2.0, tight", wide="2.0, wide"))
    from reader_ceiling import f1 as F, labels; from steady_check import written; A = lambda T: np.array(T if T is not None else [], float).reshape(-1, 3); r = lambda T: np.c_[A(T)[:, :2], np.round(A(T)[:, 2])]
    for k in ("sung", "hum"):
        S = {w: [] for w in ("two", *WAYS)}; g = {w: 0 for w in S}
        for (kind, n), q in Z.items():
            if kind != k: continue
            name = n[len(k) + 1:-6]; l = [written(name, json.loads((R / "results/reader_loop/hums" / name / "row.json").read_text())["labels"])[0]] if k == "hum" else [r(z) for z in labels(int(name), 20.)]
            for w in S: S[w].append(np.mean([F(r(q[w]), z[z[:, 0] < 11.8]) for z in l])); g[w] += int((A(q[w])[:, 2] < 36).sum())
        print(k, len(S["two"]), {w: (round(float(np.mean(v)), 1), "ghosts", g[w]) for w, v in S.items()}, "worse by over 3:", {w: int((np.array(S[w]) < np.array(S["two"]) - 3).sum()) for w in WAYS})
if __name__ == "__main__": score() if sys.argv[1] == "score" else run(int(sys.argv[2]), int(sys.argv[3]))
