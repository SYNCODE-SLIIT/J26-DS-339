"""The official test of note finding: one run, rules fixed in declarations/hum_reader_official_notes_test.json.
python tools/official_notes_test.py get            fetch the 769 official TEST recordings and the published test labels
python tools/official_notes_test.py notes dev|test write the notes of both methods (no score is worked out or shown; can be continued)
python tools/official_notes_test.py score dev|test compare with the labels, once for test
dev = our 51 practice recordings, only to check that this program works."""
import hashlib, json, sys, urllib.request, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; W = R.parent; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import reader_labels as L
OUT = R / "results/reader/official_notes"; DATA = W / "datasets/humtrans_test"; LAB = DATA / "filtered_test.zip"; DECL = R / "declarations/hum_reader_official_notes_test.json"
LAB_URL = "https://github.com/shubham-gupta-30/humming_transcription/raw/refs/heads/main/heurestic_filtered_onsets_offsets/filtered_test.zip"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def frozen():
    """stop if anything changed after the rules were written"""
    d = json.loads(DECL.read_text(encoding="utf8")); bad = [f for f, h in d["frozen_sha256"].items() if sha(R / f) != h]
    if bad: sys.exit(f"changed after the declaration: {bad}")

def keys(part):
    if part == "dev": import reader_data as RD; return RD.ready("dev")
    return sorted(json.loads((W / "datasets/humtrans/train_valid_test_keys.json").read_text())["TEST"])

def get():
    sys.path.insert(0, str(W / "tools")); from collect_humtrans_r1 import URL, RangeFile
    frozen(); (DATA / "audio").mkdir(parents=True, exist_ok=True); ks = keys("test")
    if not LAB.is_file(): LAB.write_bytes(urllib.request.urlopen(LAB_URL, timeout=60).read())
    def part(q):
        z = zipfile.ZipFile(RangeFile(URL)); names = {Path(x).stem: x for x in z.namelist() if x.lower().endswith(".wav")}; n = 0
        for k in q:
            p = DATA / "audio" / f"{k}.wav"
            if k in names and not p.is_file(): t = p.with_suffix(".part"); t.write_bytes(z.read(names[k])); t.replace(p)
            n += p.is_file()
        return n
    with ThreadPoolExecutor(4) as e: print("recordings", sum(e.map(part, [ks[i::4] for i in range(4)])), "of", len(ks), "labels sha256", sha(LAB))

def write(a):
    k, part = a; p = OUT / part / f"{k}.json"
    if p.is_file(): return 1
    import soundfile as sf, torch; torch.set_num_threads(1)
    from bpdr_sts import reader_app as A; from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.full_speed import full_speed; from bpdr_sts.hum_tune import HumError, hum_notes, read_hum; from bpdr_sts.note_repair import frame_energy_db
    full_speed(); o = dict(k=k)
    try:
        x, sr = sf.read(L.audio(k) if part == "dev" else DATA / "audio" / f"{k}.wav", dtype="float32", always_2d=True); x = x[:, int(np.argmax((x ** 2).mean(0)))]; t, f, v = F(x, sr)[:3]; db = frame_energy_db(x, sr, t)
        for n, N in (("rules", hum_notes(t, f, v, db)), ("model", A.load().notes(x, sr, t, f, v, db))):
            try: m = [int(q["midi"]) for q in read_hum(N)["versions"]["song"]]
            except HumError: m = [int(round(69 + q["cents"] / 100)) for q in N]
            o[n] = dict(on=[float(q["on"]) for q in N], midi=m)
    except Exception as e: o["failed"] = repr(e)
    t = p.with_suffix(".tmp"); t.write_text(json.dumps(o)); t.replace(p); return 1

def score(part):
    from published_score import score as S
    if part == "test":
        frozen(); L.Z = LAB; L._zips.cache_clear()
        if (OUT / "test_result.json").is_file(): sys.exit("The test was already scored: " + str(OUT / "test_result.json"))
    ks = keys(part); P = {k: json.loads((OUT / part / f"{k}.json").read_text()) for k in ks}; rng = np.random.default_rng(0); out = dict(failed=[k for k in ks if "failed" in P[k]]); empty = dict(on=[], midi=[])
    lab = {k: L.truth(k) for k in ks}; out["published_labels_not_usable"] = [k for k in ks if k in L.names() and lab[k] is None]; fixed = {k: T for k, T in lab.items() if T is not None}; plain = {k: np.array(L.score(k)) for k in ks}; st = {k for k in fixed if L.steady(k)}; new = ("M03", "M04", "M05"); known = ("F01", "F02", "F03", "F04", "F05", "M01")
    for name, Y in (("MAIN published labels", fixed), ("published labels that follow the score", {k: T for k, T in fixed.items() if k in st}), ("published labels, never heard singers", {k: T for k, T in fixed.items() if k[:3] in new}), ("published labels, singers from training", {k: T for k, T in fixed.items() if k[:3] in known}), *((f"published labels, {w}", {k: T for k, T in fixed.items() if k[:3] == w}) for w in ("M02",) + new), ("all files, original labels", plain)):
        if not Y: continue
        q = sorted(Y); so = np.array([k.split("_")[1] for k in q]); u = np.unique(so); i = rng.integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); V = {m: 100 * np.array([S(Y[k], P[k].get(m, empty)["on"], P[k].get(m, empty)["midi"]) for k in q]) for m in ("rules", "model")}
        ci = lambda d: np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[i].sum(1) / C[i].sum(1), [2.5, 97.5])].round(1).tolist()
        out[name] = dict(recordings=len(q), songs=len(u), **{f"{a}, {o}": ci(V[a][:, j]) for j, o in ((1, "any octave"), (0, "exact octave")) for a in ("model", "rules")}, gain_any_octave=ci(V["model"][:, 1] - V["rules"][:, 1])); print(name); [print("   ", a, b) for a, b in out[name].items()]
    print("failed", len(out["failed"]), "labels not usable", len(out["published_labels_not_usable"])); (OUT / f"{part}_result.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    what, part = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "test"
    if what == "get": get()
    elif what == "notes":
        if part == "test": frozen()
        (OUT / part).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(5) as e: print("written", sum(e.map(write, [(k, part) for k in keys(part)], chunksize=2)))
    else: score(part)
