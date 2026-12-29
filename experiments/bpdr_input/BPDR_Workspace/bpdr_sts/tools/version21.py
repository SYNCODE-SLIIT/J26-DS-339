"""2.1 (softer cuts) against 2.0. python tools/version21.py try|test PART OF | score try|test"""
import importlib.util, sys
from version2 import *
sys.path.insert(0, str(R.parent / "component1_v2")); [sys.modules.pop(k) for k in list(sys.modules) if k == "component1" or k.startswith("component1.")]
import component1.handover as N2; from component1.repair import repair; from component1 import smooth as SM
O15 = R / "results/version21b"; O15.mkdir(exist_ok=True)
def cut(n, T, S, w, k, c, soft): g = SM.curve(n, whole(T), S, w, k, c, soft); return [float((g < -6).mean() * 100), float((g < -15).mean() * 100), float(np.abs(np.diff(g)).max() / 2)]   # % of time, % of time, steepest dB per ms
def go21(mode, i, m):
    torch.set_num_threads(1)
    if mode == "test": hums("test2", i, m); J = [("test2", p) for p in sorted(O13.glob("test2_*.json"))]
    else: J = [("gate", p) for p in sorted(O13.glob("gate_*.json"))[1::3]] + [("sung", d) for kind, d in jobs() if kind == "sung"]
    for kind, p in J if mode == "test" else J[i::m]:
        f = O15 / f"{kind}_{p.name if kind == 'sung' else p.stem}.json"
        if f.is_file() or (mode == "test" and [k for k in json.loads((O11 / "split.json").read_text())["test2"]].index(p.stem[6:]) % m != i): continue
        if kind == "sung": q = json.loads((C / f"sung_{p.name}.json").read_text()); x = load2(p); lab = [whole(l).tolist() for l in q["labels"][1:]]
        else:
            q = json.loads(p.read_text())
            if not q: continue
            x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); l = written(q["name"], q["labels"][0])[0]; lab = [l[l[:, 0] < 9.8].tolist()]
        T = AR(q["inside"]); rd = N2.next_reader; y1, k1, b, r1 = N2.shape(x, T, rd); y2, k, S, r2, V, w = repair(x, T, rd, y1, k1, r1); y3, c, sf_, r3 = SM.smooth(x, T, rd, V, S, w, k, r2); one = np.ones(len(T))
        f.write_text(json.dumps(dict(name=q["name"], kind=kind, inside=q["inside"], labels=lab, before=b.tolist(), ours=r1.tolist(), two=r2.tolist(), soft=r3.tolist(), cut2=cut(len(x), T, S, w, k, one, one < 0), cut3=cut(len(x), T, S, w, k, c, sf_))))
def score21(mode):
    from better_search import held
    A = [json.loads(p.read_text()) for p in sorted(O15.glob("*.json"))]
    for name, sel in ((("hums", lambda q: q["kind"] == "gate"), ("singing", lambda q: q["kind"] == "sung"), ("new singers", lambda q: q["kind"] == "sung" and held(q["name"]))) if mode == "try" else (("TEST 2, hums", lambda q: q["kind"] == "test2"),)):
        Q = [q for q in A if sel(q)]
        if not Q: continue
        who = [q["name"] if q["kind"] == "sung" else q["name"][:3] for q in Q]; LL = [[AR(l) for l in q["labels"]] for q in Q]; print(f"\n{name}: {len(Q)}"); table(Q, LL, who, ("before", "ours", "two", "soft")); F = lambda k: np.array([np.mean([f1(whole(q[k]), l) for l in ls]) for q, ls in zip(Q, LL)]); d = F("soft") - F("two"); g = np.array([d[[w == p for w in who]].mean() for p in sorted(set(who))]); print("  2.1 minus 2.0 by person", round(float(g.mean()), 1), np.percentile(g[np.random.default_rng(0).integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)); print("  cut over 6 dB, over 15 dB (% of time), steepest dB/ms: 2.0", np.mean([q["cut2"] for q in Q], 0).round(2), "2.1", np.mean([q["cut3"] for q in Q], 0).round(2))
if __name__ == "__main__": score21(sys.argv[2]) if sys.argv[1] == "score" else go21(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
