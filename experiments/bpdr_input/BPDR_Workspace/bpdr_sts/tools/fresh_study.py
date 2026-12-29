"""The window study on recordings kept back until now. Rule in PLAN.md. python tools/fresh_study.py run PART OF | score"""
from window_study import *
from careful_search import fresh_jobs
O8 = R / "results/fresh_study"; O8.mkdir(exist_ok=True)
def run8(i, m):
    import reader_labels as L
    from hum_hand_over import sung
    from reader_ceiling import VOC
    for kind, n, at in fresh_jobs()[i::m]:
        f = O8 / f"{kind}_{n}_{at:.0f}.json"
        if f.is_file(): continue
        d = O8 / "files" / f.stem; d.mkdir(parents=True, exist_ok=True); p = VOC / f"Audio/vocadito_{n}.wav" if kind == "sung" else L.audio(n); x, sr = sf.read(p, always_2d=True); x = x[int(at * sr): int((at + 20) * sr)]; sf.write(d / "input.wav", x, sr); end = len(x) / sr; lab = []
        if kind == "hum": lab = [np.array(sung(n, 20)).tolist()]
        else:
            for a in ("A1", "A2"): q = np.loadtxt(VOC / f"Annotations/Notes/vocadito_{n}_notes{a}.csv", delimiter=",", ndmin=2); q = q[(q[:, 0] >= at) & (q[:, 0] + q[:, 2] / 2 < at + end)]; lab.append(np.c_[q[:, 0] - at, q[:, 2], np.round(12 * np.log2(q[:, 1] / 440) + 69)].tolist())
        r = H.prepare(d / "input.wav", d)
        if "private" not in r: f.write_text(json.dumps(dict(kind=kind, name=str(n), refused=r["message"]))); continue
        s = r["private"]; T = AR(s["inside_notes"]); x = H._to_rate(*H._load(d / "input.wav")); x = x * min(1., .98 / np.abs(x).max()); out = dict(kind=kind, name=str(n), labels=lab, comp=[s["read_before"], s["read_after"]])
        for k, rd in (("2048", reader(2048)), ("4096", reader(4096)), ("Basic Pitch", basic)): _, _, a, b = H.shape(x, T, rd); out[k] = [a.tolist(), b.tolist()]
        f.write_text(json.dumps(out))
def score8():
    whole = lambda T: np.c_[AR(T)[:, :2], np.round(AR(T)[:, 2])]; r = np.random.default_rng(0); Q = [json.loads(p.read_text()) for p in sorted(O8.glob("*_*.json"))]; print("refused:", [(q["name"], q["refused"]) for q in Q if "refused" in q]); Q = [q for q in Q if "refused" not in q]; res = {}
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0
    for kind in ("hum", "sung"):
        Z = [q for q in Q if q["kind"] == kind]; I = r.integers(0, len(Z), (4000, len(Z))); ci = lambda e: np.percentile(e[I].mean(1), [2.5, 97.5]).round(1).tolist(); G = {}; print(f"\n{kind}: {len(Z)} recordings")
        for w in ("comp", "2048", "4096", "Basic Pitch"):
            F = lambda j: np.array([np.mean([f1(whole(q[w][j]), whole(l)) for l in q["labels"]]) for q in Z]); u, v = F(0), F(1); G[w] = v - u; h = b = 0
            for q in Z:
                for l in q["labels"]: x, y = hit(whole(q[w][0]), whole(l)), hit(whole(q[w][1]), whole(l)); h += int((y & ~x).sum()); b += int((x & ~y).sum())
            res[f"{kind} {w}"] = [float(u.mean()), float(v.mean()), float(G[w].mean()), ci(G[w]), h, b]; print(f"  {'component 1.2.0' if w == 'comp' else w:16s} {u.mean():5.1f} to {v.mean():5.1f} | {G[w].mean():+5.1f} {ci(G[w])} | helped {h} harmed {b}")
        e = G["4096"] - G["2048"]; res[kind + " 4096-2048"] = [float(e.mean()), ci(e)]; print(f"  gain at 4096 minus gain at 2048 {e.mean():+.1f} {ci(e)}")
    (O8 / "result.txt").write_text(json.dumps(res, indent=1))
if __name__ == "__main__": run8(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else score8()
