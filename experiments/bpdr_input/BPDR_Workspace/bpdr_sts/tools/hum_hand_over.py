"""The frozen component on practice hums. python tools/hum_hand_over.py run PART OF | score     (rule in PLAN.md)"""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import hand_over as H, reader_labels as L
O = R / "results/reader_loop/hums"
def keys(): import reader_data as RD; return [k for k in sorted(RD.ready("dev")) if L.truth(k) is not None and L.audio(k)]
def sung(k, end):
    """published times, pitch really hummed (middle 60% of each note)"""
    from bpdr_sts.decomposition import extract_f0_independent
    x, sr = sf.read(L.audio(k), dtype="float32", always_2d=True); t, f, v = extract_f0_independent(x[: int(end * sr), int(np.argmax((x ** 2).mean(0)))], sr)[:3]; out = []
    for a, b, _ in np.array(L.truth(k), float):
        m = (t > a + .2 * (b - a)) & (t < b - .2 * (b - a)) & np.asarray(v, bool) & (np.nan_to_num(f) > 0)
        if (a + b) / 2 < end and m.sum() >= 2: out.append([a, b - a, float(np.round(np.median(69 + 12 * np.log2(f[m] / 440))))])
    return out
def run(i, m):
    for k in keys()[i::m]:
        d = O / k
        if (d / "row.json").is_file(): continue
        t = time.time(); d.mkdir(parents=True, exist_ok=True); x, sr = sf.read(L.audio(k), always_2d=True); sf.write(d / "input.wav", x[: 20 * sr], sr); q = H.prepare(d / "input.wav", d); (d / "row.json").write_text(json.dumps(dict(k=k, status=q["handoff_status"], message=q["message"], part=q.get("part_changed", 0), labels=sung(k, min(20, len(x) / sr))))); print(k, q["handoff_status"], round(time.time() - t), "s", flush=True)
def score():
    from reader_ceiling import f1; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0; Q = [json.loads(p.read_text()) for p in sorted(O.glob("*/row.json"))]; F, h, w, st = [], 0, 0, [q["status"] for q in Q]
    for q in Q:
        s = json.loads((O / q["k"] / "component1_report.json").read_text()); s = s.get("private", {}); l = np.array(q["labels"]).reshape(-1, 3)
        if "read_before" not in s: continue
        a, b, T = (np.array(s[z]).reshape(-1, 3) for z in ("read_before", "read_after", "inside_notes")); T[:, 2] = np.round(T[:, 2]); F.append([f1(a, l), f1(b, l), f1(T, l), len(l), len(a)]); A, B = hit(a, l), hit(b, l); h += (B & ~A).sum(); w += (A & ~B).sum()
    F = np.array(F); d = F[:, 1] - F[:, 0]; print(len(Q), {s: st.count(s) for s in set(st)}, "| before %.1f after %.1f our notes %.1f | labels %.1f, notes read %.1f" % tuple(F.mean(0)), "| gain %+.1f" % d.mean(), np.percentile(d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5]).round(1), "up/down", (d > 0).sum(), (d < 0).sum(), "helped/harmed", h, w, "changed %.1f%%" % (100 * np.mean([q["part"] for q in Q])))
if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else score()
