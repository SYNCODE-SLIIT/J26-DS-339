"""The 1.2 loop with another fixed reader: Basic Pitch (Spotify, Apache-2.0). Rule in PLAN.md. python tools/second_reader.py time | run PART OF | score"""
import json, sys, time, tempfile, io, contextlib
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "tools"), str(R / "src")]; sys.path.append(str(R.parent / "readers/basic_pitch"))
from true_notes_limit import *
O5 = R / "results/second_reader"; O5.mkdir(exist_ok=True); _M = None; AR = lambda v: np.array(v, float).reshape(-1, 3)
def basic(x):
    """rows of start, length, semitone, one note at a time"""
    global _M
    with contextlib.redirect_stdout(io.StringIO()):
        from basic_pitch.inference import predict, Model
        if _M is None: _M = Model(R.parent / "readers/basic_pitch/basic_pitch/saved_models/icassp_2022/nmp.onnx")
        with tempfile.TemporaryDirectory() as d: p = Path(d) / "a.wav"; sf.write(p, x, H.SR, subtype="PCM_16"); N = predict(p, _M)[2]
    keep = []
    for a, b, m, v, *_ in sorted(N, key=lambda n: -n[3]):
        if all(min(b, z[1]) - max(a, z[0]) <= .03 for z in keep): keep.append((a, b, m))
    return AR([[a, b - a, m] for a, b, m in sorted(keep)])
def load(q): d = R / "results/reader_loop" / ("hums" if q["kind"] == "hum" else "component") / q["name"]; x = H._to_rate(*H._load(d / "input.wav")); return x * min(1., .98 / np.abs(x).max())
def run5(i, m):
    for p in sorted(C.glob("*.json"))[i::m]:
        f = O5 / p.name
        if f.is_file(): continue
        q = json.loads(p.read_text()); x = load(q); T = AR(q["inside"]); y, k, a, b = H.shape(x, T, basic); f.write_text(json.dumps(dict(before=a.tolist(), after=b.tolist(), knobs=k.tolist(), next_reads=H.next_reader(y).tolist())))
def person(q): return q["name"].split("_")[0] if q["kind"] == "hum" else VOICE.get(q["name"], q["name"])
def score5():
    global VOICE
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    import csv; VOICE = {}
    for c in (R.parent / "datasets/vocadito").rglob("*metadata*.csv"):
        for r in csv.reader(open(c, encoding="utf8")):
            if r and r[0].strip().isdigit(): VOICE[r[0].strip()] = r[1].strip()
    whole = lambda T: np.c_[AR(T)[:, :2], np.round(AR(T)[:, 2])]; hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0; r = np.random.default_rng(0); res = {}
    Q = [{**json.loads((C / p.name).read_text()), **{"b_" + k: v for k, v in json.loads(p.read_text()).items()}} for p in sorted(O5.glob("*_*.json"))]
    for kind in ("hum", "sung"):
        Z = [q for q in Q if q["kind"] == kind]; P = sorted({person(q) for q in Z}); print(f"\n{kind}: {len(Z)} recordings, {len(P)} people")
        for name, a, b in (("Basic Pitch asks itself", "b_before", "b_after"), ("Vishwa's reader on the Basic Pitch version", "before", "b_next_reads"), ("Vishwa's reader, 1.2", "before", "ours")):
            F = lambda k: np.array([np.mean([f1(whole(q[k]), whole(l)) for l in q["labels"]]) for q in Z]); u, v = F(a), F(b); e = v - u; g = np.array([e[[person(q) == p for q in Z]].mean() for p in P]); ci = np.percentile(g[r.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1); h = w = 0
            for q in Z:
                for l in q["labels"]: A, B = hit(whole(q[a]), whole(l)), hit(whole(q[b]), whole(l)); h += int((B & ~A).sum()); w += int((A & ~B).sum())
            res[f"{kind} {name}"] = [float(u.mean()), float(v.mean()), float(g.mean()), ci.tolist(), h, w]; print(f"  {name:45s} {u.mean():5.1f} to {v.mean():5.1f} | by person {g.mean():+.1f} {ci} | helped {h} harmed {w}")
    (O5 / "result.txt").write_text(json.dumps(res, indent=1))
if __name__ == "__main__":
    if sys.argv[1] == "time": q = json.loads(sorted(C.glob("*.json"))[0].read_text()); x = load(q); basic(x); t = time.time(); n = basic(x); print(round(time.time() - t, 2), "s", len(x) / H.SR, "s sound"); print(n[:6].round(2).tolist()); print(q["labels"][0][:6])
    elif sys.argv[1] == "run": run5(int(sys.argv[2]), int(sys.argv[3]))
    else: score5()
