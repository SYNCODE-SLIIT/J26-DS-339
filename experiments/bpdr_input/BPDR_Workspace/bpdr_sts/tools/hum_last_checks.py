"""Rules in PLAN.md (TWO LAST CHECKS). python tools/hum_last_checks.py run PART OF | score"""
from hum_hand_over import *
from reader_transfer_lite import half_window
half = lambda x, sr=H.SR: np.array(half_window(x, sr), float).reshape(-1, 3)
def load(k):
    from math import gcd; from scipy.signal import resample_poly
    x, sr = sf.read(O / k / "input.wav", always_2d=True); x = x[:, int(np.argmax((x ** 2).mean(0)))]; g = gcd(sr, H.SR); n = round(len(x) * H.SR / sr); y = resample_poly(x, H.SR // g, sr // g); y = np.pad(y, (0, max(0, n - len(y))))[:n]; return y * min(1., .98 / np.abs(y).max())
if __name__ == "__main__" and sys.argv[1] == "run":
    for k in keys()[int(sys.argv[2])::int(sys.argv[3])]:
        p = O / k / "last.json"
        if p.is_file(): continue
        y = load(k); T = np.array(json.loads((O / k / "component1_report.json").read_text())["private"]["inside_notes"]); w = np.ones(len(T)) * .5; r = {n: H.next_reader(y * H.gain(q, T[:, 0], len(y))).tolist() for n, q in (("blind, before", -w), ("blind, after", w))}; z, kn, a, b = H.shape(y, T, half); r.update({"half window: as it is": a.tolist(), "half window: loop": b.tolist()}); p.write_text(json.dumps(r))
elif __name__ == "__main__":
    from reader_ceiling import f1; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0; V = lambda q: np.array(q, float).reshape(-1, 3); K = keys(); A = {k: V(json.loads((O / k / "row.json").read_text())["labels"]) for k in K}; C = {k: {**json.loads((O / k / "controls.json").read_text()), **json.loads((O / k / "last.json").read_text())} for k in K}; ix = np.random.default_rng(0).integers(0, len(K), (4000, len(K))); F = {w: np.array([f1(V(C[k][w]), A[k]) for k in K]) for w in C[K[0]]}
    for w, base in (("component", "before"), ("no_loop", "before"), ("blind, before", "before"), ("blind, after", "before"), ("half window: loop", "half window: as it is")): d = F[w] - F[base]; h = [(hit(V(C[k][w]), A[k]), hit(V(C[k][base]), A[k])) for k in K]; print(f"{w:20s} {F[base].mean():.1f} -> {F[w].mean():.1f} gain {d.mean():+.1f}", np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1), "helped/harmed", sum((a & ~b).sum() for a, b in h), sum((b & ~a).sum() for a, b in h))
    for w in ("no_loop", "blind, before", "blind, after"): d = F["component"] - F[w]; print("component minus", w, round(d.mean(), 1), np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1))
