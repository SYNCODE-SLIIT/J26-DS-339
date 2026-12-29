"""Second grouping for the tune check: add up the evidence over time instead of cutting each moment. Same rule, same left-out people and songs. WIN=1 HOP=.25 python tools/tune_check2.py"""
from tune_check import *
import pickle
def pieces(P, off, S, dt):
    """stretches whose summed evidence (log odds minus off, per second) is highest and at least S; taken one after another"""
    e = (np.log(np.clip(P, 1e-4, 1 - 1e-4) / np.clip(1 - P, 1e-4, 1)) - off) * dt; e = np.clip(e, -4 * dt, 4 * dt); out = []
    def look(a, b):
        if b <= a: return
        best, cur, st, r = -1, 0, a, None
        for i in range(a, b):
            if cur <= 0: cur, st = 0, i
            cur += e[i]
            if cur > best: best, r = cur, (st, i + 1)
        if best >= S: out.append(r); look(a, r[0]); look(r[1], b)
    look(0, len(e)); return sorted(out)
def full(z, P):
    """evidence on an even grid; pauses carry none"""
    g = np.arange(0, len(z["c"]) * K.FRAME, K.STEP); q = np.full(len(g), .5); i = np.clip(np.round((z["T"] - K.WINDOW / 2) / K.STEP).astype(int), 0, len(g) - 1); q[i] = P; return q
def spans(z, P, off, S): return [(a * K.STEP + K.WINDOW / 2 - K.STEP / 2, (b - 1) * K.STEP + K.WINDOW / 2 + K.STEP / 2) for a, b in pieces(full(z, P), off, S, K.STEP)]
def found(Q, a, b): o = [max(0, min(b, d) - max(a, c)) for c, d in Q]; return bool(o) and max(o) >= .5 * (b - a)
def tunes(Z):
    for z in Z:
        for a in range(0, max(1, len(z["c"]) - 700), 1500): k = (z["T"] >= a * .01 + K.WINDOW / 2) & (z["T"] < a * .01 + 15 - K.WINDOW / 2); yield dict(T=z["T"][k] - a * .01, X=z["X"][k], c=z["c"][a:a + 1500])
if __name__ == "__main__":
    Z = pickle.loads((O / "prepared.pkl").read_bytes()); who = sorted({z["who"] for z in Z["mix"]}); rng = np.random.default_rng(0); ci = lambda v: np.percentile(np.array(v)[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5]).round(1).tolist()
    for name, f in (("5 numbers", lambda z: z["A"]), ("10 numbers", lambda z: z["Q"]), ("all 15", lambda z: np.c_[z["A"], z["Q"]])):
        for z in Z["whole"] + Z["mix"]: z["X"] = f(z)
        def make(L, M):
            X = np.concatenate([z["X"] for z in L]); y = np.concatenate([[z["kind"] == "read"] * len(z["X"]) for z in L]).astype(bool); w = np.concatenate([[1 / len(z["X"])] * len(z["X"]) for z in L]); W = K.fit(X, y, w); G = [(q, K.chance(q["X"], W)) for q in tunes([z for z in L if z["kind"] != "read"])]; H = [(m, K.chance(m["X"], W)) for m in M if m["kind"] == "spoken middle"]; J = [(m, K.chance(m["X"], W)) for m in M if m["kind"] == "all sung"]; best = (-1, 0, 9)
            for off in (-1, 0, 1, 2):
                for S in np.arange(.25, 8, .25):
                    if np.mean([len(spans(q, p, off, S)) > 0 for q, p in G]) <= .05 and np.mean([len(spans(m, p, off, S)) > 0 for m, p in J]) <= .05: best = max(best, (np.mean([found(spans(m, p, off, S), *m["true"]) for m, p in H]), off, S), key=lambda q: q[0]); break
            W["off"], W["least"] = float(best[1]), float(best[2]); return W
        r = {k: [] for k in ("found", "sung", "read", "edges", "n")}
        for w in who:
            M = [m for m in Z["mix"] if m["who"] == w]; songs = {m["song"] for m in M}; out = lambda z: z["who"] != w and z["song"] not in songs; W = make([z for z in Z["whole"] if out(z) and z["kind"] != "dev hum" and len(z["X"])], [m for m in Z["mix"] if out(m)]); Q = [(m, spans(m, K.chance(m["X"], W), W["off"], W["least"])) for m in M]; r["found"].append(100 * np.mean([found(q, *m["true"]) for m, q in Q if m["kind"] == "spoken middle"])); r["sung"].append(100 * np.mean([len(q) > 0 for m, q in Q if m["kind"] == "all sung"])); r["read"].append(100 * np.mean([len(q) > 0 for m, q in Q if m["kind"] == "all read"]))
            for m, q in Q:
                if m["kind"] == "spoken middle" and found(q, *m["true"]): c, d = max(q, key=lambda s: min(m["true"][1], s[1]) - max(m["true"][0], s[0])); r["edges"] += [abs(c - m["true"][0]), abs(d - m["true"][1])]
        W = make([z for z in Z["whole"] if z["kind"] != "dev hum" and len(z["X"])], Z["mix"]); W["window"], W["step"] = K.WINDOW, K.STEP; h = np.mean([len(spans(z, K.chance(z["X"], W), W["off"], W["least"])) > 0 for z in Z["whole"] if z["kind"] == "dev hum"]); (O / f"sum_{name.replace(' ', '_')}.json").write_text(json.dumps(W))
        print(f"window {K.WINDOW:g} s, {name}: spoken parts found {np.mean(r['found']):.1f} {ci(r['found'])} | all sung asked {np.mean(r['sung']):.1f} {ci(r['sung'])} | all read asked {np.mean(r['read']):.1f} | practice hums asked {100 * h:.1f} | edge error {np.median(r['edges']):.2f} s | off {W['off']} least {W['least']}", flush=True)
