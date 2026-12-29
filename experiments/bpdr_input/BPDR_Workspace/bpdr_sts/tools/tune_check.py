"""Does the tune check find the spoken part in a recording, and does it leave real tunes alone? Rule in PLAN.md (TUNE HELPER, step 1).
python tools/tune_check.py prepare | score | open     (open = the one look at MTG-QBH)"""
import difflib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools"), str(R.parent / "tune_helper")]
from tune_helper import tunecheck as K
from bpdr_sts import voice_kind as V
D = R / "datasets/nus48e/nus-smc-corpus_48"; import os; K.WINDOW, K.STEP = float(os.environ.get("WIN", 2)), float(os.environ.get("HOP", .5)); O = R / ("results/tune_check" + ("" if K.WINDOW == 2 else f"_{K.WINDOW:g}s")); O.mkdir(parents=True, exist_ok=True)
def line(x, sr):
    from bpdr_sts.decomposition import extract_f0_independent as F
    t, f, v = F(np.asarray(x, np.float32), sr)[:3]; g = np.arange(0, len(x) / sr, K.FRAME); i = np.clip(np.searchsorted(t, g - .005), 0, len(t) - 1); return g, np.asarray(f)[i], np.asarray(v, bool)[i]
def both(x, sr):
    """our five numbers and the ten numbers of the check we already have, on the same windows"""
    g, f, v = line(x, sr); c = K.cents(f, v); B = V.bands(np.asarray(x, float), sr, g); n, h = int(K.WINDOW / K.FRAME), int(K.STEP / K.FRAME); T, A, Q = [], [], []
    for a in range(0, max(1, len(c) - n + h), h):
        a = min(a, max(0, len(c) - n)); p = K.numbers(c[a:a + n]); q = V.measure(g[a:a + n], f[a:a + n], v[a:a + n], B[a:a + n])
        if p is not None and q is not None: T.append((a + min(n, len(c)) / 2) * K.FRAME); A.append(p); Q.append(q)
    return dict(T=np.array(T), A=np.array(A).reshape(-1, 5), Q=np.array(Q).reshape(-1, 10), c=c)
def sound(p):
    from math import gcd; from scipy.signal import resample_poly
    x, sr = sf.read(p); x = x if x.ndim == 1 else x.mean(1); g = gcd(sr, 22050); return x if sr == 22050 else resample_poly(x, 22050 // g, sr // g)
def phones(p): return [(q[2].lower(), float(q[0]), float(q[1])) for q in (l.split() for l in p.read_text().split("\n")) if len(q) > 2 and q[2] not in ("sil", "sp")]
def mixes(who, song):
    """real singing with a really spoken middle by the same person, same words, same order; controls: the same cuts with everything sung, or everything read"""
    S, Rd = (D / who / k / f"{song}.wav" for k in ("sing", "read")); a, b, sr = sound(S), sound(Rd), 22050; A, B = phones(S.with_suffix(".txt")), phones(Rd.with_suffix(".txt")); M = [(i + k, j + k) for i, j, n in difflib.SequenceMatcher(None, [q[0] for q in A], [q[0] for q in B], autojunk=False).get_matching_blocks() for k in range(n)]; rng = np.random.default_rng([ord(z) for z in who + song]); out = []
    loud = lambda z: np.sqrt(np.mean(z[np.abs(z) > .1 * np.abs(z).max()] ** 2)) + 1e-9
    def join(P):
        y = np.zeros(0); n = int(.02 * sr); r = np.linspace(0, 1, n)
        for z in P: z = z / loud(z) * .08; y = z if not len(y) else np.r_[y[:-n], y[-n:] * (1 - r) + z[:n] * r, z[n:]]
        return y / max(1, np.abs(y).max() / .95)
    cut = lambda z, s, e: z[int(s * sr):int(e * sr)]
    for _ in range(400):
        if len(out) == 9: break
        t0 = rng.uniform(A[0][1], A[-1][2] - 14); near = lambda t: min(range(len(M)), key=lambda k: abs(A[M[k][0]][1] - t)); k0, k1 = near(t0), near(t0 + rng.uniform(4, 6)); L = rng.uniform(2, 4); k2 = next((k for k in range(k1, len(M)) if B[M[k][1]][1] - B[M[k1][1]][1] >= L), None)
        if k2 is None: continue
        k3 = near(A[M[k2][0]][1] + rng.uniform(4, 6)); s, r = [A[M[k][0]][1] for k in (k0, k1, k2, k3)], [B[M[k][1]][1] for k in (k0, k1, k2, k3)]
        if not (3 < s[1] - s[0] < 8 and 3 < s[3] - s[2] < 8 and 1.5 < r[2] - r[1] < 6 and s[2] - s[1] < 14 and r[1] - r[0] > 1 and r[3] - r[2] > 1): continue
        for kind, P in (("spoken middle", (cut(a, *s[:2]), cut(b, *r[1:3]), cut(a, *s[2:]))), ("all sung", (cut(a, *s[:2]), cut(a, *s[1:3])[: 6 * sr], cut(a, *s[2:]))), ("all read", (cut(b, *r[:2]), cut(b, *r[1:3]), cut(b, *r[2:])))): e = len(P[0]) / sr; out.append(dict(who=who, song=song, kind=kind, true=(e, e + len(P[1]) / sr), **both(join(P), sr)))
    return out
def whole(a):
    kind, who, song, p = a; x, sr = sound(p), 22050; return dict(kind=kind, who=who, song=song, **both(x / max(1e-9, np.abs(x).max()), sr))
def job(a): return ("mix", mixes(*a[1:])) if a[0] == "mix" else ("whole", whole(a))
def hums(n=90):
    import reader_data as RD, reader_labels as L
    ks = [k for k in RD.ready("train") if L.audio(k)]; return [("hum", k[:3], k, str(L.audio(k))) for k in np.random.default_rng(0).choice(ks, n, False)] + [("dev hum", k[:3], k, str(L.audio(k))) for k in RD.ready("dev") if L.audio(k) and L.truth(k) is not None]
def prepare():
    J = [(k, p.parent.parent.name, p.stem, str(p)) for k in ("sing", "read") for p in sorted(D.glob(f"*/{k}/*.wav"))] + hums() + [("mix", p.parent.parent.name, p.stem) for p in sorted(D.glob("*/sing/*.wav"))]
    with ProcessPoolExecutor(3) as E: Z = list(E.map(job, J, chunksize=2))
    import pickle; (O / "prepared.pkl").write_bytes(pickle.dumps(dict(whole=[z for k, z in Z if k == "whole"], mix=[m for k, z in Z if k == "mix" for m in z]))); print(len(J), "files;", sum(len(z) for k, z in Z if k == "mix"), "joined recordings")
def train(L, key):
    """windows of read files = no tune; sung and hummed files = tune. The cut lets at most 5% of the 15 s pieces of the training tunes be asked about"""
    X = np.concatenate([z[key] for z in L]); y = np.concatenate([[z["kind"] == "read"] * len(z[key]) for z in L]).astype(bool); w = np.concatenate([[1 / len(z[key])] * len(z[key]) for z in L if len(z[key])]); W = K.fit(X, y, w); P = []
    for z in L:
        if z["kind"] == "read": continue
        p = K.chance(z[key], W)
        for a in range(0, max(1, len(z["c"]) - 700), 1500): k = (z["T"] >= a * .01 + 1) & (z["T"] < a * .01 + 14); P.append((z["T"][k] - a * .01, p[k], z["c"][a:a + 1500]))
    W["cut"] = float(next((c for c in np.arange(.3, .99, .02) if np.mean([len(K.parts(*q, c)) > 0 for q in P]) <= .05), .99)); return W
def auc(p, y): r = np.argsort(np.argsort(p)) + 1; n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
def score():
    import pickle
    Z = pickle.loads((O / "prepared.pkl").read_bytes()); who = sorted({z["who"] for z in Z["mix"]}); rng = np.random.default_rng(0); ci = lambda v: np.percentile(np.array(v)[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5]).round(1).tolist(); res = {}
    for name, key in (("tune check", "A"), ("the check we have, trained again", "Q")):
        r = {k: [] for k in ("windows", "found", "asked, all sung", "read, asked", "edges")}
        for w in who:
            M = [m for m in Z["mix"] if m["who"] == w]; songs = {m["song"] for m in M}; W = train([z for z in Z["whole"] if z["who"] != w and z["song"] not in songs and z["kind"] != "dev hum"], key); p, y, hit, edge = [], [], [], []
            for m in M:
                P = K.chance(m[key], W); Q = K.parts(m["T"], P, m["c"], W["cut"]); a, b = m["true"]
                if m["kind"] == "spoken middle":
                    k = (np.abs(m["T"] - a) > .7) & (np.abs(m["T"] - b) > .7); p.append(P[k]); y.append((m["T"][k] > a) & (m["T"][k] < b)); o = [max(0, min(b, d) - max(a, c)) for c, d in Q]; ok = bool(o) and max(o) >= .5 * (b - a); hit.append(ok)
                    if ok: c, d = Q[int(np.argmax(o))]; edge += [abs(c - a), abs(d - b)]
                else: r["asked, all sung" if m["kind"] == "all sung" else "read, asked"].append((w, len(Q) > 0))
            r["windows"].append(100 * auc(np.concatenate(p), np.concatenate(y))); r["found"].append(100 * np.mean(hit)); r["edges"] += edge
        full = train([z for z in Z["whole"] if z["kind"] != "dev hum"], key); H = [len(K.parts(z["T"], K.chance(z[key], full), z["c"], full["cut"])) > 0 for z in Z["whole"] if z["kind"] == "dev hum"]; by = lambda k: [100 * np.mean([b for a, b in r[k] if a == w]) for w in who]; res[name] = dict(windows_right=[round(np.mean(r["windows"]), 1), ci(r["windows"])], spoken_part_found=[round(np.mean(r["found"]), 1), ci(r["found"])], asked_all_sung=[round(np.mean(by("asked, all sung")), 1), ci(by("asked, all sung"))], asked_all_read=round(np.mean(by("read, asked")), 1), asked_practice_hums=[round(100 * np.mean(H), 1), len(H)], edge_error_s=round(float(np.median(r["edges"])), 2), cut=round(full["cut"], 2)); print(name, json.dumps(res[name]))
        (O / f"model_{key}.json").write_text(json.dumps(full))
    (O / "result.json").write_text(json.dumps(res, indent=1)); print("joined recordings", len(Z["mix"]), "people", len(who))
if __name__ == "__main__": {"prepare": prepare, "score": score}[sys.argv[1]]()
