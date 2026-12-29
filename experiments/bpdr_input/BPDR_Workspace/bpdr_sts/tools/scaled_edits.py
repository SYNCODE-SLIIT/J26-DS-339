"""Control for the window study: edit lengths fitted to each window. Rule in PLAN.md. python tools/scaled_edits.py run WINDOW PART OF | score"""
from window_study import *
O9 = R / "results/scaled_edits"; O9.mkdir(exist_ok=True)
def run9(w, i, m):
    H.BEFORE, H.AFTER = .09 * w / 4096, .07 * w / 4096
    for p in sorted(C.glob("*.json"))[i::m]:
        f = O9 / f"{w}_{p.name}"
        if f.is_file(): continue
        q = json.loads(p.read_text()); x = load(q); _, _, a, b = H.shape(x, AR(q["inside"]), reader(w)); f.write_text(json.dumps([a.tolist(), b.tolist()]))
def score9():
    whole = lambda T: np.c_[AR(T)[:, :2], np.round(AR(T)[:, 2])]; r = np.random.default_rng(0); SR2.VOICE = {}; res = {}
    for kind in ("hum", "sung"):
        P = [p for p in sorted(C.glob(kind + "_*.json"))]; Q = [json.loads(p.read_text()) for p in P]; W_ = sorted({person(q) for q in Q}); I = r.integers(0, len(W_), (4000, len(W_))); ci = lambda e: np.percentile(e[I].mean(1), [2.5, 97.5]).round(1).tolist(); G = {}; print("\n" + kind)
        def gain(L): e = np.array([np.mean([f1(whole(z[1]), whole(l)) - f1(whole(z[0]), whole(l)) for l in q["labels"]]) for q, z in zip(Q, L)]); return np.array([e[[person(q) == k for q in Q]].mean() for k in W_])
        base = gain([json.loads((O7 / p.name).read_text())["4096"] for p in P])
        for w in (1024, 2048, 8192):
            if not all((O9 / f"{w}_{p.name}").is_file() for p in P): print("  missing", w); continue
            o, n = gain([json.loads((O7 / p.name).read_text())[str(w)] for p in P]), gain([json.loads((O9 / f"{w}_{p.name}").read_text()) for p in P]); e = base - n; res[f"{kind} {w}"] = [float(o.mean()), float(n.mean()), ci(n), float(e.mean()), ci(e)]; print(f"  window {w}: old edits {o.mean():+.1f}, fitted edits {n.mean():+.1f} {ci(n)} | gain at 4096 minus this {e.mean():+.1f} {ci(e)}")
    (O9 / "result.txt").write_text(json.dumps(res, indent=1))
if __name__ == "__main__": run9(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])) if sys.argv[1] == "run" else score9()
