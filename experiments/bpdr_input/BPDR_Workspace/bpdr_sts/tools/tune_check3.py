"""Which spoken parts are missed? Same training as tune_check2, 15 numbers, 1 s. Prints by length and by person. WIN=1 HOP=.25"""
from tune_check2 import *
def make(L, M):
    X = np.concatenate([z["X"] for z in L]); y = np.concatenate([[z["kind"] == "read"] * len(z["X"]) for z in L]).astype(bool); w = np.concatenate([[1 / len(z["X"])] * len(z["X"]) for z in L]); W = K.fit(X, y, w); G = [(q, K.chance(q["X"], W)) for q in tunes([z for z in L if z["kind"] != "read"])]; H, J = ([(m, K.chance(m["X"], W)) for m in M if m["kind"] == k] for k in ("spoken middle", "all sung")); best = (-1, 0, 9)
    for off in (-1, 0, 1, 2):
        for S in np.arange(.25, 8, .25):
            if np.mean([len(spans(q, p, off, S)) > 0 for q, p in G]) <= .05 and np.mean([len(spans(m, p, off, S)) > 0 for m, p in J]) <= .05: best = max(best, (np.mean([found(spans(m, p, off, S), *m["true"]) for m, p in H]), off, S), key=lambda q: q[0]); break
    W["off"], W["least"] = float(best[1]), float(best[2]); return W
if __name__ == "__main__":
    Z = pickle.loads((O / "prepared.pkl").read_bytes()); who = sorted({z["who"] for z in Z["mix"]}); D3 = []
    for z in Z["whole"] + Z["mix"]: z["X"] = np.c_[z["A"], z["Q"]]
    for w in who:
        M = [m for m in Z["mix"] if m["who"] == w]; songs = {m["song"] for m in M}; out = lambda z: z["who"] != w and z["song"] not in songs; W = make([z for z in Z["whole"] if out(z) and z["kind"] != "dev hum" and len(z["X"])], [m for m in Z["mix"] if out(m)])
        for m in M:
            q = spans(m, K.chance(m["X"], W), W["off"], W["least"])
            if m["kind"] == "spoken middle": a, b = m["true"]; D3.append((w, m["song"], b - a, found(q, a, b), bool(q) and any(min(b, d) > max(a, c) for c, d in q), np.isfinite(m["c"][int(a * 100):int(b * 100)]).mean(), W["least"]))
            elif m["kind"] == "all sung" and q: print("asked about real singing:", w, m["song"], np.round(q, 1).tolist())
    L = np.array([d[2] for d in D3]); H = np.array([d[3] for d in D3]); T = np.array([d[4] for d in D3])
    for a, b in ((1.5, 2.5), (2.5, 3.5), (3.5, 6)): k = (L >= a) & (L < b); print(f"spoken part {a}-{b} s: {k.sum()} parts, found {100 * H[k].mean():.0f}%, touched {100 * T[k].mean():.0f}%")
    for w in who: k = np.array([d[0] == w for d in D3]); print(w, f"found {100 * H[k].mean():.0f}%", "missed:", sorted({d[1] for d, h in zip(D3, H) if d[0] == w and not h}))
