"""Repair 2 in PLAN.md. python tools/noise_fix.py ticks_dev | ticks_final"""
import json, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
import hard_test as H
from kind_fix import W, R
OUT = R / "results/hard_test"; OTHER = dict(vacuum="validation/2-106072-A-36", rain="validation/2-101676-A-10", clock="validation/2-119748-A-38", breath="validation/2-50774-A-23"); FIRST = dict(H.NOISE, breath="1-18631-A-23")
def noisy(x, sr, way, takes): H.NOISE = takes; y = H.spoil(x, sr, way); return y / max(1., np.abs(y).max())
def hums():
    import note_repair_eval as E, reader_data as RD; used = {n[4:] for n, *_ in H.voices()}; k = [k for k in sorted(RD.ready("dev")) if k not in used]; return k[::2][:20], k[1::2] + k[::2][20:]
def _hum(a):
    k, take, sets = a; import note_repair_eval as E, train_reader as TR, voice_package as V, clicks; x, sr = sf.read(E.H / f"audio/{k}.wav"); x = x if x.ndim == 1 else x.mean(1); T = TR.load(k)["T"][:, [0, 2]]; tmp = Path(tempfile.mkdtemp()) / "a.wav"; r = {}
    for way in ("clean", "clock"):
        sf.write(tmp, noisy(x, sr, way, take), sr, subtype="PCM_16")
        for s in sets: clicks.JUMP, clicks.SHARE = s if s else (1e9, .5); p = V.make(tmp, kind_from_user="humming"); r[f"{way} {s}"] = H.f1(np.array([[q["on"], q["midi"]] for q in p["notes"]], float).reshape(-1, 2), T, True)
    return r
def ticks(which, take, sets):
    with ProcessPoolExecutor(3) as ex: X = list(ex.map(_hum, [(k, take, sets) for k in hums()[which]]))
    m = {q: round(float(np.mean([x[q] for x in X])), 1) for q in X[0]}; print(len(X), "hums"); [print("  ", q, v) for q, v in m.items()]; return m
def ticks_dev(): ticks(0, FIRST, [None, (3., .5), (4., .5), (4., .3), (3., .3)])
def ticks_final():
    import clicks; f = OUT / "repair_ticks.json"; assert not f.is_file(), "already looked"; s = (clicks.JUMP, clicks.SHARE); m = ticks(1, OTHER, [None, s]); f.write_text(json.dumps(m, indent=1)); print("PASS" if m["clean None"] - m[f"clock {s}"] <= 10 and m["clean None"] - m[f"clean {s}"] <= 1 else "FAIL")
KIND = R / "results/voice_kind/noise"; NEW = R / "results/voice_kind/noise/not_used_model.json"
def _clip(a):
    """ten numbers of one clip, clean or with noise, read like the package reads it"""
    (p, start, kind, who, song, right), way, takes = a; from bpdr_sts import voice_kind as V; from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    i = sf.info(p); n = int(9 * i.samplerate); x, sr = sf.read(p, start=max(0, int((i.frames - n) * start)), frames=n, dtype="float32"); x = x if x.ndim == 1 else x[:, 1] if right else x.mean(1)
    if len(x) < sr or np.abs(x).max() < .003: return None
    x = noisy(x, sr, way, takes).astype(np.float32); x, _ = pre(x, sr); t, f, v = F(x, sr)[:3]; M = V.windows(x, sr, t, f, v)[1]; return (kind, who, song, M) if len(M) else None
def clips():
    from kind_fix import lists; L = lists(); D = R.parent / "datasets/mir_1k/files/MIR-1K"; nus = [(*j, False) for j in L["nus"] if abs(j[1] - .4) < .01]; hum = [(*j, False) for j in L["hum"][::2]]
    return nus + hum + [(p, .4, k, "m_" + p.stem.split("_")[0], "m", True) for d, k in (("LyricsWav", 0), ("UndividedWavfile", 2)) for p in sorted((D / d).glob("*.wav"))]
def read(way, which):
    """one file per noise and take, so it can be stopped and started again"""
    import pickle; KIND.mkdir(parents=True, exist_ok=True); f = KIND / f"{way}_{which}.pkl"
    if f.is_file(): return
    with ProcessPoolExecutor(3) as ex: X = list(ex.map(_clip, [(c, way, dict(first=FIRST, other=OTHER)[which]) for c in clips()], chunksize=4))
    pickle.dump(X, open(f, "wb")); print(way, which, len(X), "none", sum(x is None for x in X), flush=True)
def read_all(): [read(w, t) for w, t in [("clean", "first")] + [(w, "first") for w in OTHER] + [("rain", "other"), ("clock", "other")]]
def table():
    import pickle; return {f.stem: pickle.load(open(f, "rb")) for f in KIND.glob("*_*.pkl")}
def _fold(a):
    """trains without one person (and one NUS song) and gives the chance of talking for what was left out"""
    import kind_fix as KF, train_voice_kind as K; from bpdr_sts import voice_kind as V; who, song = a; D = table(); train = [x for n in ("clean_first", *(f"{w}_first" for w in OTHER)) for x in D[n] if x and x[1] != who and not (song and x[2] == song)]; new = K.train(train); old = json.loads(V.WEIGHTS.read_text()); out = []
    for n in ("clean_first", "rain_other", "clock_other"): out += [(n, x[0], x[1], KF.talk(x, old)[0], KF.talk(x, new)[0]) for x in D[n] if x and x[1] == who and (not song or x[2] == song)]
    return out
def choose():
    X = [x for x in table()["clean_first"] if x]; J = sorted({(x[1], x[2] if x[0] != 1 and not x[1].startswith("m_") else "") for x in X})
    with ProcessPoolExecutor(3) as ex: L = [q for r in ex.map(_fold, J) for q in r]
    import pickle; pickle.dump(L, open(KIND / "scores.pkl", "wb")); grp = lambda q: "hum" if q[1] == 1 else "mir" if q[2].startswith("m_") else "nus"
    for col, name in ((3, "T"), (4, "N")):
        for c in [.65] + [round(float(v), 2) for v in np.arange(.95, .29, -.05)]:
            f = lambda n, g, talking: 100 * float(np.mean([q[col] >= c for q in L if q[0] == n and grp(q) == g and (q[1] == 0) == talking])); tc = min(f("clean_first", g, True) for g in ("nus", "mir")); tn = min(f(n, g, True) for n in ("rain_other", "clock_other") for g in ("nus", "mir")); wrong = {n[:5]: [round(f(n, g, False), 1) for g in ("nus", "mir", "hum")] for n in ("clean_first", "rain_other", "clock_other")}; print(name, c, "talking found clean/noisy (worst)", round(tc, 1), round(tn, 1), "tunes called talking nus/mir/hum", wrong, "average", round(np.mean(list(wrong.values())), 1), "OK" if tc >= 97 and tn >= 90 else "")
def build(c="0.4"):
    import train_voice_kind as K; D = table(); NEW.write_text(json.dumps(dict(K.train([x for n in ("clean_first", *(f"{w}_first" for w in OTHER)) for x in D[n] if x]), talk_from=float(c)))); print("saved", NEW.name, c)
def _song(a):
    n, way = a; import kind_fix as KF; from bpdr_sts import voice_kind as V; from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    x, sr = sf.read(H.VOC / f"Audio/vocadito_{n}.wav"); x = noisy(x if x.ndim == 1 else x.mean(1), sr, way, OTHER).astype(np.float32); x, _ = pre(x, sr); t, f, v = F(x, sr)[:3]; l = (0, 0, 0, V.windows(x, sr, t, f, v)[1]); w = json.loads(NEW.read_text()); return dict(n=n, way=way, before=round(KF.talk(l, json.loads(V.WEIGHTS.read_text()))[0], 3), now=round(KF.talk(l, w)[0], 3))
def final():
    f = OUT / "repair_talking.json"; assert not f.is_file(), "already looked"; c = json.loads(NEW.read_text())["talk_from"]
    with ProcessPoolExecutor(3) as ex: X = list(ex.map(_song, [(n, w) for w in ("clean", "rain", "clock") for n in range(1, 41)]))
    f.write_text(json.dumps(X, indent=1)); new = lambda n: n not in H.SUNG; r = {w: dict(before=sum(q["before"] >= .65 for q in X if q["way"] == w), now=sum(q["now"] >= c for q in X if q["way"] == w), now_without_test_h=sum(q["now"] >= c and new(q["n"]) for q in X if q["way"] == w), which=[(q["n"], q["now"]) for q in X if q["way"] == w and q["now"] >= c]) for w in ("clean", "rain", "clock")}
    for w, q in r.items(): print(w, q)
    print("PASS" if r["clean"]["now"] <= 2 and r["rain"]["now"] <= 4 and r["clock"]["now"] <= 4 else "FAIL")
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
