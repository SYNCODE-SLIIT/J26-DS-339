"""What does our note model get wrong on the gate hums (person left out)? python tools/finder_errors.py"""
from sure_gate import *
Q = [json.loads(p.read_text()) for p in sorted(O13.glob("gate_*.json"))]; Q = [q for q in Q if q]; S = []; D = []; W_ = []
for q in Q:
    T = AR(q["inside"]); l = written(q["name"], q["labels"][0])[0]; l = l[l[:, 0] < 9.8]; o = np.abs(T[:, None, 0] - l[None, :, 0]); r = {}
    for tol in (.05, .1): r[f"start {int(tol*1000)} ms"] = 200 * (match(csr_matrix((o <= tol).astype(int)), perm_type="row") >= 0).sum() / (len(T) + len(l))
    r["start+pitch"] = f1(whole(T), l); j = o.argmin(0); ok = o.min(0) <= .1; d = T[j[ok], 2] - l[ok, 2]; r["pitch right | start found"] = 100 * np.mean(np.round(T[j[ok], 2]) == l[ok, 2]); r["pitch within .7"] = 100 * np.mean(np.abs(d) < .7)
    r["with one tuning shift (true)"] = 100 * np.mean(np.abs(d - np.median(d)) < .5); c = T[:, 2] - np.round(T[:, 2]); a = np.angle(np.mean(np.exp(2j * np.pi * T[:, 2]))) / (2 * np.pi); r["with tuning guessed"] = 100 * np.mean(np.round(T[j[ok], 2] - a) == l[ok, 2]); S.append(r); D += [e for e in (T[o.argmin(0), 0] - l[:, 0])[ok]]
    W_.append(q["name"][:3])
print(len(Q)); [print(f"{k:30s} {np.mean([s[k] for s in S]):5.1f}  by person", {p: round(float(np.mean([s[k] for s, w in zip(S, W_) if w == p]))) for p in sorted(set(W_))}) for k in S[0]]; print("start error ms, percentiles 10 50 90:", (1000 * np.percentile(D, [10, 50, 90])).round())
