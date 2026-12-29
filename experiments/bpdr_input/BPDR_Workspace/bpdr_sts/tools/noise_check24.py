"""The one check of 2.4 in noise (rule in PLAN.md). python tools/noise_check24.py run PART OF | switch PART OF | score"""
import json, sys, hashlib
import bad_input_now as BI
from bad_input_now import *
OK = R / "results/noise_check24"; (OK / "files").mkdir(parents=True, exist_ok=True); NZ = R.parent / "datasets/environmental_noise/check24"; from scipy.signal import resample_poly
def rest():
    used = {p for _, p in some()}; return [("hum", p) for p in sorted((O / "hums").glob("*/input.wav")) if p not in used] + [("sung", p) for p in sorted((O / "component").glob("*/input.wav"), key=lambda p: int(p.parent.name)) if p not in used]
def noisy(x, sr, name, take):
    x = x * (.5 / np.abs(x).max()); n, r = sf.read(NZ / f"{name}_{take}.wav"); n = n if n.ndim == 1 else n.mean(1); n = resample_poly(n, sr, r) if r != sr else n; n = np.tile(n, len(x) // len(n) + 1)[: len(x)]; loud = np.sqrt(np.mean(x[np.abs(x) > .02 * np.abs(x).max()] ** 2)); y = x + n * loud / np.sqrt(np.mean(n ** 2)) * 10 ** (-10 / 20); return y / max(1., np.abs(y).max())
def jobs():
    L = rest(); return [(k, p, w, 3 + (i % 3)) for i, (k, p) in enumerate(L) for w in ("clean", "vacuum", "clock")] + [(k, p, w, 3 + (i % 3)) for i, (k, p) in enumerate(L[::3][:20]) for w in ("washing", "keyboard")]
def run(i, m):
    import torch; torch.set_num_threads(1)
    for kind, p, w, take in jobs()[i::m]:
        f = OK / f"{kind}_{p.parent.name}_{w}.json"
        if f.is_file(): continue
        x, sr = sf.read(p, always_2d=True); x = x[: 12 * sr, int(np.argmax((x ** 2).mean(0)))]; d = OK / "files" / f.stem; out = dict(kind=kind, name=p.parent.name, way=w, take=take)
        for ear, tag in ((False, "old"), (True, "new")):
            e = d / tag; e.mkdir(parents=True, exist_ok=True); sf.write(e / "input.wav", x if w == "clean" else noisy(x, sr, w, take), sr, subtype="PCM_16"); H.NOISE_EAR = ear; r = H.prepare(e / "input.wav", e); a = r["accepted_audio"]
            out[tag] = H.next_reader(H._load(a)[0]).tolist() if a else None; out[tag + "_hash"] = hashlib.sha256(Path(a).read_bytes()).hexdigest() if a else None; out[tag + "_kind"] = r.get("voice_kind"); out[tag + "_warn"] = r.get("warnings")
            if tag == "old" and w != "clean": raw, q = H._load(e / "input.wav"); out["raw"] = H.next_reader(H._to_rate(raw, q)).tolist()
        f.write_text(json.dumps(out))
def switch(i, m):
    """the switch only, nothing scored: practice hums and the hums of the two spent tests"""
    import torch; torch.set_num_threads(1); import sure_notes as SN; from component1.engine import noise_ear as E; from component1.engine.decomposition import extract_f0_independent as F0; from component1.engine.preprocess import preprocess_universal_vocal as pre
    N = [p.parent.name for p in sorted((O / "hums").glob("*/input.wav"))]; T = sorted({json.loads(p.read_text())["name"] for g in ("version2/test_*.json", "version23/test2_*.json") for p in (R / "results").glob(g)}); out = {}
    for where, k in ([("practice", k) for k in N] + [("spent tests", k) for k in T])[i::m]:
        x, sr = H._load(O / "hums" / k / "input.wav" if where == "practice" else SN.L.audio(k)); x = H._to_rate(x, sr)[: 10 * H.SR if where != "practice" else None]; x = x * min(1., .98 / np.abs(x).max()); z = pre(x.astype(np.float32), H.SR, enable_hdemucs=False)[0]; out[f"{where} {k}"] = E.disagree(*F0(z, H.SR)[:3], E.swift(x, H.SR))
    (OK / f"switch_{i}.txt").write_text(json.dumps(out))
def score():
    from reader_ceiling import f1, labels; from steady_check import written; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    A = lambda v: np.array(v if v is not None else [], float).reshape(-1, 3); W = lambda v: np.c_[A(v)[:, :2], np.round(A(v)[:, 2])]; hit = lambda a, l: (match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0) if len(a) else np.zeros(len(l), bool); rng = np.random.default_rng(0)
    def lab(q):
        l = [written(q["name"], json.loads((O / "hums" / q["name"] / "row.json").read_text())["labels"])[0]] if q["kind"] == "hum" else [W(l) for l in labels(int(q["name"]), 20.)]; return [z[z[:, 0] < 11.8] for z in l]
    Q = {(q["kind"], q["name"], q["way"]): q for q in (json.loads(p.read_text()) for p in sorted(OK.glob("*.json")))}; F = lambda q, k: float(np.mean([f1(W(q[k]), l) if q[k] else 0. for l in lab(q)])); print(len(Q), "of", len(jobs()))
    for kind in ("hum", "sung"):
        C = {n: F(q, "old") for (k, n, w), q in Q.items() if k == kind and w == "clean"}; Cn = {n: F(q, "new") for (k, n, w), q in Q.items() if k == kind and w == "clean"}; same = [q["old_hash"] == q["new_hash"] for (k, n, w), q in Q.items() if k == kind and w == "clean"]; print(f"\n{kind} clean n {len(C)}: 2.3 {np.mean(list(C.values())):.1f}, 2.4 {np.mean(list(Cn.values())):.1f}, same file {sum(same)} of {len(same)}"); G = {}; gap = [0., 0.]; h = b = 0
        for w in ("vacuum", "clock", "washing", "keyboard"):
            Z = [q for (k, n, v), q in Q.items() if k == kind and v == w]
            if not Z: continue
            o, n, r, c = (np.array(v) for v in ([F(q, "old") for q in Z], [F(q, "new") for q in Z], [F(q, "raw") for q in Z], [C[q["name"]] for q in Z])); print(f"  {w:9s} n {len(Z):2d} raw {r.mean():.1f} 2.3 {o.mean():.1f} 2.4 {n.mean():.1f} | 2.3 on the same clean ones {c.mean():.1f} | refused {sum(q['old'] is None for q in Z)} / {sum(q['new'] is None for q in Z)} | called humming {sum(q['old_kind'] == 'humming' for q in Z)} / {sum(q['new_kind'] == 'humming' for q in Z)}")
            if w in ("vacuum", "clock"):
                gap[0] += (c - o).mean() / 2; gap[1] += (c - n).mean() / 2
                for q, d in zip(Z, n - o): G.setdefault(q["name"][:3] if kind == "hum" else q["name"], []).append(d)
                for q in Z:
                    for l in lab(q): u, v = hit(W(q["old"]), l), hit(W(q["new"]), l); h += int((v & ~u).sum()); b += int((u & ~v).sum())
        def mix(T): v = np.zeros(12); T = W(T); [v.__setitem__(int(m) % 12, v[int(m) % 12] + d) for _, d, m in T]; return v - v.mean()
        like = lambda T, l: float(mix(T) @ mix(l) / max(1e-9, np.linalg.norm(mix(T)) * np.linalg.norm(mix(l)))) if T else 0.; starts = lambda T, l: f1(np.c_[W(T)[:, :2], np.full(len(W(T)), 60.)], np.c_[l[:, :2], np.full(len(l), 60.)]) if T else 0.
        for w in ("clean", "vacuum", "clock"):
            Z = [q for (k, n, v), q in Q.items() if k == kind and v == w]; print(f"  stand-ins, {w}: " + " | ".join(f"{tag} key mix {100 * np.mean([np.mean([like(q[tag], l) for l in lab(q)]) for q in Z]):.0f} starts {np.mean([np.mean([starts(q[tag], l) for l in lab(q)]) for q in Z]):.1f}" for tag in ("old", "new")))
        g = np.array([np.mean(v) for v in G.values()]); print(f"  vacuum and clock: distance to clean {gap[0]:.1f} to {gap[1]:.1f} | gain by person {g.mean():+.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)} | helped {h} harmed {b}")
if __name__ == "__main__": score() if sys.argv[1] == "score" else {"run": run, "switch": switch}[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3]))
