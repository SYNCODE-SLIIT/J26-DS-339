"""Do the Tune Helper versions keep the TRUE tune of a hum? Rule in PLAN.md. python tools/true_tune_check.py run PART OF | score"""
import difflib, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "tools"), str(R / "src"), str(R.parent / "tune_helper"), str(R.parent / "component1")]
import numpy as np, soundfile as sf
O = R / "results/true_tune_check"; O.mkdir(exist_ok=True); C = R / "results/true_notes_limit"; L = R.parent / "datasets/librispeech_dev2/LibriSpeech/dev-clean-2"; CUT = 10.
def words(i):
    F = sorted(L.rglob("*.flac")); r = np.random.default_rng(100 + i)
    while True:
        f = F[int(r.integers(len(F)))]
        if 5 <= sf.info(f).duration <= 9: return f
def run(i, m):
    from tune_helper import better as B; from component1.handover import _load, _to_rate, next_reader
    J = sorted(C.glob("hum_*.json"))
    for k in range(i, len(J), m):
        f = O / J[k].name
        if f.is_file(): continue
        q = json.loads(J[k].read_text()); x = _to_rate(*_load(R / "results/reader_loop/hums" / q["name"] / "input.wav")); T = [n for n in q["labels"][0] if n[0] + n[1] <= CUT]; end = T[-1][0] + T[-1][1] + .15; h = x[: int(end * 22050)]; w = _to_rate(*_load(words(k))); cut = lambda N: [n for n in N if n[0] < end]
        out = dict(true=T, raw=next_reader(h).tolist(), **{"1.2.0": cut(q["ours"])})
        try: out.update({v["kind"]: next_reader(v["sound"]).tolist() for v in B.words_on_tune(w, h)})
        except B.CanNot as e: print(f.stem, "words:", e, flush=True)
        try: out["better"] = next_reader(B.sing_better(h)["sound"]).tolist()
        except B.CanNot as e: print(f.stem, "better:", e, flush=True)
        f.write_text(json.dumps(out))
def tune(a, t):
    one = lambda N: [int(round(m)) for i, (_, _, m) in enumerate(N) if i == 0 or round(m) != round(N[i - 1][2])]; a, t = one(a), one(t); best = (0., 0)
    for s in range(-30, 31):
        if not a: break
        D = np.zeros((len(a) + 1, len(t) + 1), int)
        for i, p in enumerate(a):
            for j, z in enumerate(t): D[i + 1, j + 1] = D[i, j] + 1 if p + s == z else max(D[i, j + 1], D[i + 1, j])
        best = max(best, (200 * D[-1, -1] / (len(a) + len(t)), s))
    return best
def both(a, t):
    from reader_ceiling import f1
    a, t = np.array(a, float).reshape(-1, 3), np.array(t, float).reshape(-1, 3); t[:, 2] = np.round(t[:, 2]); s0 = tune(a, t)[1]; best = 0.
    if not len(a): return 0.
    a[:, 2] = np.round(a[:, 2]) + s0
    for v in np.unique(np.r_[1., np.exp(np.linspace(np.log(.5), np.log(2), 141))]):
        q = a[:, 0] * v; d = (t[:, 0][None] - q[:, None])[a[:, 2][:, None] == t[:, 2][None]]
        for z in np.unique(np.round(d / .04) * .04):
            y = a.copy(); y[:, 0] = q + z; hit = 0; used = set()
            for s, _, m in y:
                k = np.flatnonzero((np.abs(t[:, 0] - s) <= .05) & (t[:, 2] == m)); k = [j for j in k if j not in used]
                if k: used.add(k[0]); hit += 1
            best = max(best, 200 * hit / (len(a) + len(t)))
    return best
def one(p): q = json.loads(p.read_text()); return {k: (tune(q[k], q["true"])[0], both(q[k], q["true"]), len(q[k]) / len(q["true"])) for k in q if k != "true"}
def score():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as E: Q = list(E.map(one, sorted(O.glob("hum_*.json"))))
    r = np.random.default_rng(0); res = {}
    for k in ("raw", "1.2.0", "clear", "song", "better"):
        Z = [q for q in Q if k in q]; row = [len(Z)]
        for j in (0, 1): e = np.array([q[k][j] - q["1.2.0"][j] for q in Z]); ci = np.percentile(e[r.integers(0, len(e), (4000, len(e)))].mean(1), [2.5, 97.5]); row += [round(float(np.mean([q[k][j] for q in Z])), 1), round(float(e.mean()), 1), ci.round(1).tolist()]
        res[k] = row + [round(float(np.mean([q[k][2] for q in Z])), 2)]; print(f"{k:7s} n {row[0]} | tune {row[1]:5.1f} against 1.2.0 {row[2]:+5.1f} {row[3]} | tune and rhythm {row[4]:5.1f} against 1.2.0 {row[5]:+5.1f} {row[6]} | notes per true note {res[k][-1]}")
    (O / "result.txt").write_text(json.dumps(res, indent=1))
if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else score()
