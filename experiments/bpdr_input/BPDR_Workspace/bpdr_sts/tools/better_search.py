"""A better search for the same small loudness edits (rule in PLAN.md, DOES THE MODEL NEED TRAINING).
python tools/better_search.py run ours|true PART OF | score A|B|true"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; W = R.parent; sys.path[:0] = [str(W / "component1"), str(R / "src"), str(R / "tools")]
import component1.handover as H
O = R / "results/true_notes_limit"; C = R / "results/better_search"; C.mkdir(parents=True, exist_ok=True); TRY = (-.5, .5, -1., 1.)
WHO = {int(r["track_id"]): r["singer_id"] for r in csv.DictReader(open(W / "datasets/vocadito/vocadito_metadata.csv"))}
SEEN = {WHO[int("".join(c for c in str(t) if c.isdigit()))] for t in json.loads((W / "results/studio/w3/declaration.json").read_text())["vocadito_train_excluded"]}
def held(n): return WHO[int(n)] not in SEEN
def group(q): return ("A" if q["name"][:3] in ("F01", "F02", "F03") else "B") if q["kind"] == "hum" else "B" if held(q["name"]) else "A"
def agree(r, T): return 2 * float((np.abs(H.errors(r, T)) <= .05).sum()) / max(1, len(r) + len(T))
def clean(x, T, k, first, read):
    """takes back edits that hurt, twice; returns knobs and the reading"""
    on, n = T[:, 0], len(x); e0 = np.abs(H.errors(first, T)); k = k.copy(); now = read(x * H.gain(k, on, n))
    for _ in range(2):
        bad = (k != 0) & (np.abs(H.errors(now, T)) > e0 - .01)
        if not bad.any(): break
        k[bad] = 0; now = read(x * H.gain(k, on, n))
    return k, now
def v1(x, T, first, read):
    on, n = T[:, 0], len(x); e = e0 = H.errors(first, T); k = np.zeros(len(T)); best, kept = np.abs(e0), k.copy()
    for r in range(H.ROUNDS):
        k = np.where(np.abs(e) < 1, np.clip(k - .7 * np.where(np.abs(e) > .015, e, 0) / .06, -1, 1), np.where(best == 1, -1. if r == 0 else 1., kept)); e = H.errors(read(x * H.gain(k, on, n)), T); up = np.abs(e) < best; best, kept = np.where(up, np.abs(e), best), np.where(up, k, kept)
    kept[np.abs(e0) - best < .01] = 0; return clean(x, T, kept, first, read)
def v2(x, T, first, read):
    on, n = T[:, 0], len(x); e0 = np.abs(H.errors(first, T)); best, kept = e0.copy(), np.zeros(len(T)); need = e0 > .015; i = np.arange(len(T))
    for v in TRY:
        for half in (0, 1):
            m = need & (i % 2 == half)
            if m.any(): e = np.abs(H.errors(read(x * H.gain(np.where(m, v, 0.), on, n)), T)); up = m & (e < best - .005); best, kept = np.where(up, e, best), np.where(up, v, kept)
    kept[e0 - best < .01] = 0; return clean(x, T, kept, first, read)
def part(k, T, n): return float((20 * np.log10(H.gain(k, T[:, 0], n)) < -1).mean())
def run(which, i, m):
    from true_notes_limit import jobs
    for kind, d in jobs()[i::m]:
        f = C / f"{which}_{kind}_{d.name}.json"
        if f.is_file(): continue
        t = time.time(); q = json.loads((O / f"{kind}_{d.name}.json").read_text()); x, sr = H._load(d / "input.wav"); x = H._to_rate(x, sr); x = x * min(1., .98 / np.abs(x).max()); T = np.array(q["inside"] if which == "ours" else q["labels"][0], float).reshape(-1, 3); first = np.array(q["before"]).reshape(-1, 3); old = np.array(q["ours" if which == "ours" else "true"]).reshape(-1, 3)
        out = dict(kind=kind, name=d.name, labels=q["labels"], before=q["before"], old=old.tolist())
        for name, way in (("v1", v1), ("v2", v2)): k, now = way(x, T, first, H.next_reader); use = agree(now, T) > agree(old, T); out[name] = (now if use else old).tolist(); out[name + "_part"] = part(k, T, len(x)) if use else None
        s = json.loads((R / "results/component1_check/files" / f"same_{kind}_{d.name}_clean" / "component1_report.json").read_text()); out["old_part"] = s["part_changed"]; out["s"] = time.time() - t; f.write_text(json.dumps(out))
def score(g):
    from reader_ceiling import f1; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0; ar = lambda v: np.array(v, float).reshape(-1, 3)
    Q = [json.loads(p.read_text()) for p in sorted(C.glob(("true" if g == "true" else "ours") + "_*.json"))]; Q = [q for q in Q if g == "true" or group(q) == g]; rng = np.random.default_rng(0); D = {}
    for kind in ("hum", "sung"):
        Z = [q for q in Q if q["kind"] == kind]; lab = lambda q: [ar(l) for l in (q["labels"][1:] if g == "true" and kind == "sung" else q["labels"])]; S = {k: np.array([np.mean([f1(ar(q[k]), l) for l in lab(q)]) for q in Z]) for k in ("before", "old", "v1", "v2")}; print(f"{g} {kind} n {len(Z)}: untouched {S['before'].mean():.1f}, version 1.2 {S['old'].mean():.1f}, softened {100 * np.mean([q['old_part'] for q in Z]):.1f}%")
        for k in ("v1", "v2"):
            h = w = 0
            for q in Z:
                for l in lab(q): a, b = hit(ar(q["old"]), l), hit(ar(q[k]), l); h += (b & ~a).sum(); w += (a & ~b).sum()
            d = D[kind, k] = S[k] - S["old"]; ci = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5]).round(1); print(f"   {k}: {S[k].mean():.1f}, against 1.2 {d.mean():+.1f} {ci}, helped/harmed {h}/{w}, softened {100 * np.mean([q['old_part'] if q[k + '_part'] is None else q[k + '_part'] for q in Z]):.1f}%")
    for k in ("v1", "v2"): a, b = D["hum", k], D["sung", k]; z = (a[rng.integers(0, len(a), (4000, len(a)))].mean(1) + b[rng.integers(0, len(b), (4000, len(b)))].mean(1)) / 2; print(f"  both halves together {k}: {(a.mean() + b.mean()) / 2:+.1f}", np.percentile(z, [2.5, 97.5]).round(1))
if __name__ == "__main__": run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])) if sys.argv[1] == "run" else score(sys.argv[2])
