"""Test S: singing should not be mistaken for talking. Rules in PLAN.md. python tools/kind_fix.py read | choose | final"""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]; W = R.parent; OUT = R / "results/voice_kind/fix"; NEW = R / "models/voice_kind_2.json"
from bpdr_sts import voice_kind as V
import train_voice_kind as K
def lists():
    import note_repair_eval as E; S = json.loads((R / "results/one_tune/split.json").read_text()); hum = [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01") and k.split("_")[1] in set(S["train"])]; hum = hum[::max(1, len(hum) // 150)]
    return dict(nus=K.jobs_nus(), hum=[(E.H / f"audio/{k}.wav", 0., 1, k[:3], "h" + k.split("_")[1]) for k in hum], jam=[(p, .3, 2, p.stem.split("_")[0], p.stem) for p in sorted((W / "datasets/jamendo_voice").glob("*_voice.flac"))])
def read():
    OUT.mkdir(parents=True, exist_ok=True)
    for n, J in lists().items():
        if (OUT / f"{n}.pkl").is_file(): continue
        with ProcessPoolExecutor(2 if n == "jam" else 4) as ex: X = [x for x in ex.map(K.one, J, chunksize=3) if x]
        pickle.dump(X, open(OUT / f"{n}.pkl", "wb")); print(n, len(J), "read", len(X), flush=True)
def data():
    D = {n: pickle.load(open(OUT / f"{n}.pkl", "rb")) for n in ("nus", "hum", "jam")}; D["mir"] = [(V.KINDS.index(k), "m_" + w, "m", M) for w, k, _, _, M in pickle.load(open(R / "results/voice_kind/mir1k.pkl", "rb")) if len(M)]; return D
def talk(l, w): p = V.odds(l[3], w).mean(0); return float(p[0]), bool(p.argmax() == 0)
def scores(D, extra):
    """chance of talking for every clip, its person (and NUS song) never in training"""
    base = D["nus"] + D["hum"]; more = [l for n in extra for l in D[n]]; out = dict(nus=[], hum=[], mir=[])
    for a in sorted({l[1] for l in base}):
        mine = [l for l in base if l[1] == a]
        for b in sorted({l[2] for l in mine}) if mine[0][0] != 1 else [None]:
            te = [l for l in mine if b is None or l[2] == b]; w = K.train([l for l in base + more if l[1] != a and l[2] not in {q[2] for q in te}]); out["hum" if b is None else "nus"] += [(l[0], talk(l, w)) for l in te]
    for a in sorted({l[1] for l in D["mir"]}): w = K.train(base + [l for l in more if l[1] != a]) if extra else json.loads(V.WEIGHTS.read_text()); out["mir"] += [(l[0], talk(l, w)) for l in D["mir"] if l[1] == a]
    return out
def rates(S, c):
    f = lambda n, talking: float(np.mean([(p[1] if c is None else p[0] >= c) for k, p in S[n] if (k == 0) == talking])); return dict(talk_nus=f("nus", True), talk_mir=f("mir", True), tune_nus=f("nus", False), tune_mir=f("mir", False), tune_hum=f("hum", False))
SETS = dict(B=(), C=("mir",), D=("mir", "jam"))
def arm(n): pickle.dump(scores(data(), SETS[n]), open(OUT / f"scores_{n}.pkl", "wb")); print(n, "done", flush=True)
def choose():
    S = {n: pickle.load(open(OUT / f"scores_{n}.pkl", "rb")) for n in SETS}
    r = {"A (today)": rates(S["B"], None)}
    for n, s in S.items():
        for c in np.arange(.95, .29, -.05):
            q = rates(s, c)
            if min(q["talk_nus"], q["talk_mir"]) >= .97: r[f"{n} ({c:.2f})"] = q; break
        else: r[f"{n} (none)"] = rates(s, None)
    for n, q in r.items(): print(f"{n:9s}", {k: round(100 * v, 1) for k, v in q.items()}, "tunes called talking, average", round(100 * np.mean([q["tune_nus"], q["tune_mir"], q["tune_hum"]]), 1))
def build(n, c):
    """the chosen model, trained on everything it may use, with its limit"""
    if n == "B": w = json.loads(V.WEIGHTS.read_text())
    else: D = data(); w = K.train(D["nus"] + D["hum"] + [l for k in SETS[n] for l in D[k]])
    NEW.write_text(json.dumps(dict(w, talk_from=float(c), choice=n))); print("saved", NEW.name, n, c)
def _voc(p):
    import soundfile as sf; from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    x, sr = sf.read(p, dtype="float32"); x = (x if x.ndim == 1 else x.mean(1))[: int(20 * sr)]; x, _ = pre(x, sr); t, f, v = F(x, sr)[:3]; return p.stem, V.windows(x, sr, t, f, v)[1]
def final():
    f = OUT / "final.json"; assert not f.is_file(), "the one look was already taken"; w = json.loads(NEW.read_text()); old = json.loads(V.WEIGHTS.read_text())
    with ProcessPoolExecutor(3) as ex: X = list(ex.map(_voc, sorted((W / "datasets/vocadito/Audio").glob("*.wav")), chunksize=2))
    r = {k: dict(today=talk((0, 0, 0, M), old)[1], new=talk((0, 0, 0, M), w)[0] >= w["talk_from"], chance=round(talk((0, 0, 0, M), w)[0], 2)) for k, M in X if len(M)}; out = dict(recordings=len(X), too_little_voice=len(X) - len(r), today=sum(q["today"] for q in r.values()), new=sum(q["new"] for q in r.values()), each=r); f.write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "each"}, {k: q for k, q in r.items() if q["today"] or q["new"]})
if __name__ == "__main__": dict(read=read, choose=choose, arm=arm, build=build, final=final)[sys.argv[1]](*sys.argv[2:])
