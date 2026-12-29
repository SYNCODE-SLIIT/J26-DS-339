"""The singing half of fresh_study.py split: 11 parts scored before with an earlier version, 6 later parts of recordings used before. And what each window gets wrong, before and after. python tools/fresh_split.py"""
from fresh_study import *
whole = lambda T: np.c_[AR(T)[:, :2], np.round(AR(T)[:, 2])]; r = np.random.default_rng(0)
Q = [(p.stem, json.loads(p.read_text())) for p in sorted(O8.glob("*_*.json"))]; res = {}
for name, sel in (("11 parts scored before", lambda s: s.startswith("sung") and s.endswith("_0")), ("6 later parts", lambda s: s.endswith("_20"))):
    Z = [q for s, q in Q if sel(s)]
    for w in ("4096", "2048", "Basic Pitch"): F = lambda j: np.array([np.mean([f1(whole(q[w][j]), whole(l)) for l in q["labels"]]) for q in Z]); u, v = F(0), F(1); e = v - u; ci = np.percentile(e[r.integers(0, len(e), (4000, len(e)))].mean(1), [2.5, 97.5]).round(1).tolist(); res[name + " " + w] = [len(Z), float(u.mean()), float(v.mean()), float(e.mean()), ci]; print(f"{name:24s} {w:12s} n {len(Z)} {u.mean():.1f} to {v.mean():.1f} {e.mean():+.1f} {ci} all: {e.round(1).tolist()}")
for kind in ("hum", "sung"):
    print("\n" + kind, "| share of true notes: right / right pitch but start 50-250 ms off / other pitch near / nothing near | notes read per true note")
    for w in ("1024", "2048", "4096", "8192", "Basic Pitch"):
        for j, t in ((0, "before"), (1, "after")):
            V = []
            for p in sorted(O7.glob(kind + "_*.json")):
                q = json.loads((C / p.name).read_text()); a = json.loads(p.read_text())[w][j] if w != "Basic Pitch" else json.loads((O5 / p.name).read_text())[t]; V.append(np.mean([left(whole(a), whole(l)) for l in q["labels"]], 0))
            m = np.mean(V, 0); res[f"{kind} {w} {t}"] = m.round(2).tolist(); print(f"  {w:12s} {t:7s}", m.round(1).tolist())
(O8 / "split.txt").write_text(json.dumps(res, indent=1))
