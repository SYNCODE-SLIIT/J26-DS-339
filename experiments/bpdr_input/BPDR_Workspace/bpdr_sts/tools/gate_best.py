"""the simple rival at its best: which level, on the building half. python tools/gate_best.py PART OF"""
import sys; from quiet_built import *
P = OUT / "gate"; P.mkdir(exist_ok=True); L = [j for j in G.jobs() if j[0] == "imit"]
if sys.argv[1] == "score":
    Z = {p.stem: json.loads(p.read_text()) for p in P.glob("*.json")}; Q = [dict(q, **Z[f"{q['who']}_{q['trial']}"]) for q in load("dev") if f"{q['who']}_{q['trial']}" in Z]; W = sorted({q["who"] for q in Q}); print(len(Q), {d: [round(float(np.mean([np.mean([f1(q[d], q[l]) for q in Q if q["who"] == w]) for w in W])), 1) for l in ("meant_l", "sung_l")] for d in Z[next(iter(Z))]})
else:
    for _, name, src, _ in L[int(sys.argv[1])::int(sys.argv[2])]:
        f = P / f"{name}.json"
        if f.is_file(): continue
        x = H._to_rate(*H._load(src)); f.write_text(json.dumps({str(d): H.next_reader(gate(x, d)).tolist() for d in (10., 15., 20., 25.)}))
