"""The two small models that were trained on NUS-48E (research use only), trained again on open data. NUS-48E is only the test. Rules in PLAN.md (OPEN PARTS).
python tools/open_parts.py prepare PART OF | train"""
import os; os.environ["WIN"], os.environ["HOP"] = "1", ".25"
from tune_check2 import *
import pickle, zipfile, io, train_voice_kind as VK
D_ = R.parent / "datasets"; OO = R / "results/open_parts"; (OO / "parts").mkdir(parents=True, exist_ok=True); SR = 22050
def rate(x, sr):
    from math import gcd; from scipy.signal import resample_poly
    x = x if x.ndim == 1 else x.mean(1); g = gcd(sr, SR); x = x if sr == SR else resample_poly(x, SR // g, sr // g); return x / max(1e-9, np.abs(x).max())
def list_():
    """(kind, person, song, how to get the sound)"""
    J = [("read", "v_" + p.stem.split("_")[0], "spoken", str(p)) for p in sorted((D_ / "vocalset_spoken/audio").glob("*.wav"))] + [("sing", "v_" + p.stem.split("_")[0], p.stem.split("_", 1)[1], str(p)) for p in sorted((D_ / "vocalset_songs/audio").glob("*.wav"))]
    for d in sorted((D_ / "librispeech_dev2/LibriSpeech/dev-clean-2").iterdir()): J += [("read", "l_" + d.name, p.stem, str(p)) for p in sorted(d.glob("*/*.flac"), key=lambda p: -p.stat().st_size)[:4]]
    J += [("sing", "vo_" + p.stem, p.stem, str(p)) for p in sorted((D_ / "vocadito/Audio").glob("*.wav"))] + [("sing", f"q_{i}", f"q{i}", f"zip:audio/q{i}.wav") for i in range(1, 119)]
    J += [("hum", w, k, p) for _, w, k, p in hums() if _ == "hum"]
    J += [("mix", "v_" + p.stem.split("_")[0], "row", str(p)) for p in sorted((D_ / "vocalset_spoken/audio").glob("*.wav"))]; return J
def get(p):
    if p.startswith("zip:"): x, sr = sf.read(io.BytesIO(zipfile.ZipFile(D_ / "mtg_qbh/MTG-QBH.zip").read(p[4:])))
    else: x, sr = sf.read(p)
    return rate(x[: 30 * sr], sr)
def kind10(x):
    """the ten numbers of the voice recogniser, as the component computes them, first 9 s"""
    from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    out = []
    for a in range(0, max(1, len(x) - 5 * SR), 9 * SR):
        z = x[a:a + 9 * SR].astype(np.float32)
        if len(out) == 2 or np.abs(z).max() < .01: break
        z, _ = pre(z, SR); t, f, v = F(z, SR)[:3]; T, M = V.windows(z, SR, t, f, v)
        if len(T): out.append(M)
    return out
def joins(who, spoken):
    """sung, spoken, sung by one person, cut at quiet moments; controls: all sung, all spoken"""
    S = [rate(*sf.read(p)) for p in sorted((D_ / "vocalset_songs/audio").glob(f"{who[2:]}_*.wav"))]; T = rate(*sf.read(spoken)); rng = np.random.default_rng([ord(c) for c in who]); out = []; loud = lambda z: np.sqrt(np.mean(z[np.abs(z) > .1 * np.abs(z).max()] ** 2)) + 1e-9
    def cut(x, s):
        n = int(s * SR); a = int(rng.integers(0, max(1, len(x) - n))); e = np.convolve(x ** 2, np.ones(441), "same"); q = lambda i: max(0, i - 6000) + int(np.argmin(e[max(0, i - 6000):i + 6000])) if 0 < i < len(x) else min(max(i, 0), len(x)); a, b = q(a), q(a + n); return x[a:b]
    if not S: return []
    for i in range(6):
        for kind in ("spoken middle", "all sung", "all read"):
            P = [cut(T if (kind == "all read" or (kind == "spoken middle" and j == 1)) else S[int(rng.integers(len(S)))], rng.uniform(4, 6) if j != 1 else rng.uniform(2, 4)) for j in range(3)]
            if min(map(len, P)) < SR: continue
            P = [z / loud(z) * .08 for z in P]; e = [len(z) / SR for z in P]; y = np.concatenate(P); out.append(dict(who=who, song="row", kind=kind, true=(e[0], e[0] + e[1]), **both(y / max(1, np.abs(y).max() / .95), SR)))
    return out
def prepare(i, m):
    for n, (kind, who, song, p) in list(enumerate(list_()))[i::m]:
        f = OO / f"parts/{n}.pkl"
        if f.is_file(): continue
        if kind == "mix": r = joins(who, p)
        else: x = get(p); r = dict(kind=kind, who=who, song=song, K=kind10(x), **both(x, SR))
        f.write_bytes(pickle.dumps(r))
def nus10(a): p, s, k, w, song = a; r = VK.one(a); return r
def train():
    Z = [pickle.loads(p.read_bytes()) for p in sorted((OO / "parts").glob("*.pkl"), key=lambda p: int(p.stem))]; W_, M_ = [z for z in Z if isinstance(z, dict)], [m for z in Z if isinstance(z, list) for m in z]; print(len(W_), "recordings", len(M_), "joins")
    # 1. voice recogniser
    kind = dict(read=0, hum=1, sing=2); L = [(kind[z["kind"]], z["who"], z["song"], k) for z in W_ for k in z["K"]]; F = VK.train(L); (OO / "voice_kind.json").write_text(json.dumps(F))
    N = OO / "nus.pkl"
    if not N.is_file():
        with ProcessPoolExecutor(3) as E: N.write_bytes(pickle.dumps([q for q in E.map(VK.one, VK.jobs_nus(), chunksize=4) if q]))
    Q = pickle.loads(N.read_bytes()); old = json.loads((R / "src/bpdr_sts/voice_kind.json").read_text())
    for name, G in (("old (heard these people)", old), ("open", F)): print("recogniser", name, VK.table(VK.score(Q, G)), "sung with talking chance over .35:", round(100 * np.mean([V.odds(q[3], G).mean(0)[0] > .35 for q in Q if q[0] == 2]), 1), "read with chance over .35:", round(100 * np.mean([V.odds(q[3], G).mean(0)[0] > .35 for q in Q if q[0] == 0]), 1))
    # 2. finder of parts with no clear tune, tested on the NUS joins
    P = pickle.loads((R / "results/tune_check_1s/prepared.pkl").read_bytes())
    for z in W_ + M_ + P["whole"] + P["mix"]: z["X"] = np.c_[z["A"], z["Q"]]
    from tune_check3 import make
    W = make([z for z in W_ if len(z["X"])], M_); W["window"], W["step"] = K.WINDOW, K.STEP; (OO / "find.json").write_text(json.dumps(W)); who = sorted({m["who"] for m in P["mix"]}); rng = np.random.default_rng(0)
    for name, G in (("old (heard these people)", json.loads((R.parent / "component1_v2/voice_page/find.json").read_text())), ("open", W)):
        S = [(m, spans(m, K.chance(m["X"], G), G["off"], G["least"])) for m in P["mix"]]; by = lambda k, f: np.array([100 * np.mean([f(m, q) for m, q in S if m["who"] == w and m["kind"] == k]) for w in who]); a, b, c = by("spoken middle", lambda m, q: found(q, *m["true"])), by("all sung", lambda m, q: len(q) > 0), by("all read", lambda m, q: len(q) > 0); d = [z for z in P["whole"] if z["kind"] == "dev hum"]
        print("finder", name, f"spoken parts found {a.mean():.1f}, all sung asked {b.mean():.1f}, all read asked {c.mean():.1f}, practice hums asked {100 * np.mean([len(spans(z, K.chance(z['X'], G), G['off'], G['least'])) > 0 for z in d]):.1f} | off {G['off']} least {G['least']}")
if __name__ == "__main__": prepare(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "prepare" else train()
