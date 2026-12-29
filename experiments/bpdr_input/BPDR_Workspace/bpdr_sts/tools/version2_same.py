"""Is the component's 2.0 the same as the tested one? python tools/version2_same.py PART OF"""
import sys; from version2 import *
import importlib.util
sys.path.insert(0, str(R.parent / "component1_v2")); [sys.modules.pop(k) for k in list(sys.modules) if k == "component1" or k.startswith("component1.")]
import component1.handover as N2; from component1.repair import repair
assert "component1_v2" in N2.__file__
i, m = int(sys.argv[1]), int(sys.argv[2])
for p in sorted(O13.glob("gate_*.json"))[1::30][i::m]:
    q = json.loads(p.read_text()); x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); T = AR(q["inside"]); y, S, r1, r = two(x, T, H.next_reader); a, k, f, r1b = N2.shape(x, T, N2.next_reader); y2, k2, S2, r2, *_ = repair(x, T, N2.next_reader, a, k, r1b); print(q["name"], "steadied", int(S.sum()), "same notes", bool((S == S2).all()), "same reading", np.array_equal(r, r2), "largest sample difference", float(np.abs(y - y2).max()))
