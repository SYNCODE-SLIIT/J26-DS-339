"""Pilot: do singers have their own systematic pitch mistake (jumps too small, drift)? Build singers + HumTrans training people. No test data. python tools/idea_pitch_map.py"""
from race_transformer import *
import json
def segs_tara():
    from race_today import SPLIT, OUT
    for p in sorted((OUT / "parts2").glob("*.json")):
        r = json.loads(p.read_text())
        if r["cost"] >= .9 * r["next"]: continue
        c, T, s, t = (np.array(r[k], float) for k in ("sung", "true", "seg", "t")); S = []
        for q in np.unique(s):
            k = (s == q) & np.isfinite(c) & np.isfinite(T)
            if k.sum() >= 2: S.append((t[k].mean(), np.median(c[k]), np.median(T[k])))
        if len(S) >= 6:
            S = np.array(S); z = S[0, 2] - np.round(S[0, 2]); S[:, 2] = np.round(S[:, 2] - z); yield r["s"], r["q"], S
def segs_hum():
    for r in data():
        z = r["z"]; T = z["T"]; v = np.asarray(z["v"], bool) & (np.nan_to_num(z["f"]) > 0); S = []
        for a, b, m in T[:, :3]:
            k = v & (z["t"] >= a + .15 * (b - a)) & (z["t"] < b - .15 * (b - a))
            if k.sum() >= 5: S.append((a, np.median(69 + 12 * np.log2(z["f"][k] / 440)), m))
        S = np.array(S)
        if len(S) >= 6: S[:, 2] += np.round(np.median(S[:, 1] - S[:, 2])); yield r["k"][:3], r["k"], S
for name, G_ in (("Untrained singers (4 build)", segs_tara), ("Good hummers (HumTrans)", segs_hum)):
    L = [x for x in G_()]; print(f"\n{name}: {len(L)} recordings"); W_ = sorted({x[0] for x in L}); slope = lambda Q: (lambda d, t: (d @ t) / (t @ t))(np.concatenate([np.diff(q[:, 1]) for q in Q]), np.concatenate([np.diff(q[:, 2]) for q in Q]))
    for w in W_:
        Q = [x[2] for x in L if x[0] == w]; e = np.concatenate([(q[:, 1] - q[:, 2]) - np.median(q[:, 1] - q[:, 2]) for q in Q]); d = np.concatenate([np.diff(q[:, 1]) - np.diff(q[:, 2]) for q in Q]); t = np.concatenate([np.diff(q[:, 2]) for q in Q]); big = np.abs(t) >= 4
        e1 = np.concatenate([((q[:, 1] - q[:, 2]) - np.median(q[:, 1] - q[:, 2]))[:-1] for q in Q]); e2 = np.concatenate([((q[:, 1] - q[:, 2]) - np.median(q[:, 1] - q[:, 2]))[1:] for q in Q])
        print(f"  {w}: jump size sung/meant {slope(Q):.3f} | big jumps short by {np.mean((-d * np.sign(t))[big]) * 100:5.0f} cents (n {big.sum()}) | off >50c {100 * np.mean(np.abs(e) > .5):.0f}% | next mistake alike r={np.corrcoef(e1, e2)[0, 1]:.2f}")
    res = {}; per = {}
    for w, k, S in L:
        others = [x[2] for x in L if x[0] == w and x[1] != k]; b = slope(others) if others else 1.; own = np.polyfit(S[:, 2], S[:, 1], 1)[0]; dr = np.polyfit(S[:, 0], S[:, 1] - S[:, 2], 1)[0]; mid = np.median(S[:, 1])
        def ok(x): return max(np.mean(np.round(x + f) - np.median(np.round(x + f) - S[:, 2]).round() == S[:, 2]) for f in [-np.angle(np.exp(2j * np.pi * x).mean()) / 2 / np.pi])
        loc = np.array([np.median((S[:, 1] - S[:, 2])[max(0, i - 3):i + 4][np.arange(len(S))[max(0, i - 3):i + 4] != i]) for i in range(len(S))])
        for n, x in (("plain rounding", S[:, 1]), ("singer's map from the other recordings", mid + (S[:, 1] - mid) / b), ("CHEAT: own best map", mid + (S[:, 1] - mid) / np.clip(own, .7, 1.4)), ("CHEAT: own drift removed", S[:, 1] - dr * (S[:, 0] - S[:, 0].mean())), ("CHEAT: mistakes of the neighbours removed", S[:, 1] - loc)): per.setdefault(n, []).append((w, ok(x)))
    for n, v in per.items(): m = [np.mean([y for q, y in v if q == w]) for w in W_]; print(f"  right notes, {n}: {100 * np.mean(m):.1f}", np.round(100 * np.array(m), 1) if len(W_) < 13 else "")
