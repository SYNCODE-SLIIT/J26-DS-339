"""Test H: does the component still work on harder recordings? Rules in PLAN.md. python tools/hard_test.py run | report   (run can be stopped and started again)"""
import json, sys, tempfile, time
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]; W = R.parent; OUT = R / "results/hard_test"; VOC = W / "datasets/vocadito"; ESC = W / "datasets/environmental_noise"
SUNG = [2, 4, 5, 7, 11, 12, 15, 19, 21, 22, 23, 24]; NOISE = dict(vacuum="1-100210-A-36", rain="1-17367-A-10", clock="1-21934-A-38"); WAYS = ["clean", *NOISE, "quiet", "too_loud", "telephone", "echo", "first_5s", "first_3s"]
def voices():
    import note_repair_eval as E, reader_data as RD, train_reader as TR
    for n in SUNG:
        T = []
        for a in ("A1", "A2"): q = np.loadtxt(VOC / f"Annotations/Notes/vocadito_{n}_notes{a}.csv", delimiter=",", ndmin=2); T.append(np.c_[q[:, 0], 12 * np.log2(q[:, 1] / 440) + 69])
        yield f"sung_{n}", VOC / f"Audio/vocadito_{n}.wav", T, False
    seen = {}
    for k in sorted(RD.ready("dev")):
        w = k[:3]
        if seen.get(w, 0) < 2: seen[w] = seen.get(w, 0) + 1; T = TR.load(k)["T"]; yield f"hum_{k}", E.H / f"audio/{k}.wav", [T[:, [0, 2]]], True
def spoil(x, sr, way):
    x = x[: 20 * sr]; x = x * (.5 / np.abs(x).max()); loud = lambda y: np.sqrt(np.mean(y[np.abs(y) > .02 * np.abs(y).max()] ** 2)); rng = np.random.default_rng(339)
    if way in NOISE:
        n, r = sf.read(ESC / f"{NOISE[way]}.wav"); n = n if n.ndim == 1 else n.mean(1); n = resample_poly(n, sr, r) if r != sr else n; n = np.tile(n, len(x) // len(n) + 1)[: len(x)]; return x + n * loud(x) / np.sqrt(np.mean(n ** 2)) * 10 ** (-10 / 20)
    if way == "quiet": return x * 10 ** (-30 / 20)
    if way == "too_loud": return np.clip(x * 2 * 10 ** (12 / 20), -1, 1)
    if way == "telephone": return sosfilt(butter(4, [300, 3400], "bandpass", fs=sr, output="sos"), x)
    if way == "echo": t = np.arange(int(.6 * sr)) / sr; h = rng.standard_normal(len(t)) * 10 ** (-3 * t / .6); h *= .5 / np.sqrt((h ** 2).sum()); h[0] = 1; return fftconvolve(x, h)[: len(x)]
    if way.startswith("first"): return x[: int(way[6]) * sr]
    return x
def f1(a, b, hum):
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    if not len(a) or not len(b): return 0.
    d = a[:, None, 1] - b[None, :, 1]; d = np.abs((d + 6) % 12 - 6) if hum else np.abs(d); ok = (np.abs(a[:, None, 0] - b[None, :, 0]) <= .05) & (d <= .501); return 200. * (match(csr_matrix(ok.astype(int)), perm_type="column") >= 0).sum() / (len(a) + len(b))
def run():
    import voice_package as V, game_notes; OUT.mkdir(parents=True, exist_ok=True); (OUT / ".gitignore").write_text("*\n"); tmp = Path(tempfile.mkdtemp()); L = sorted(voices(), key=lambda q: q[0])
    for way in WAYS:
        for name, path, _, hum in L:
            o = OUT / f"{name}__{way}.json"
            if o.is_file(): continue
            x, sr = sf.read(path); y = spoil(x if x.ndim == 1 else x.mean(1), sr, way); y = y if way == "quiet" or np.abs(y).max() <= 1 else y / np.abs(y).max(); sf.write(tmp / "a.wav", y, sr, subtype="PCM_16"); t = time.time()
            try: p = V.make(tmp / "a.wav"); r = dict(status=p["status"], message=p.get("message"), kind=p.get("kind", {}).get("value"), notes_from=p.get("notes_from"), key=(p.get("key") or {}).get("major_tonic_pc"), notes=[[n["on"], n["midi"] if hum else n["sung_midi"]] for n in p["notes"]], warnings=p.get("warnings"))
            except Exception as e: r = dict(status="crash", message=repr(e)[:300], notes=[])
            o.write_text(json.dumps(dict(r, seconds=round(time.time() - t, 1)))); print(name, way, r["status"], r.get("kind"), len(r["notes"]), round(time.time() - t, 1), "s", flush=True)
    game_notes.close()
def report():
    L = list(voices()); D = {(n, w): json.loads(f.read_text()) for n, *_ in L for w in WAYS for f in [OUT / f"{n}__{w}.json"] if f.is_file()}; res = {}
    def score(n, T, hum, w, cut): a = np.array(D[n, w]["notes"], float).reshape(-1, 2); return float(np.mean([f1(a[a[:, 0] < cut], t[t[:, 0] < cut], hum) for t in T]))
    for w in WAYS:
        row = dict(crash=0, asked_again=0, talking=0, extra_without_music=0, key_same=[], slowest=0.); fall = {False: [], True: []}; val = {False: [], True: []}
        for n, _, T, hum in L:
            if (n, w) not in D: continue
            r, c = D[n, w], D[n, "clean"]; row["slowest"] = max(row["slowest"], r["seconds"]); row["crash"] += r["status"] == "crash"; row["asked_again"] += r["status"] == "rejected"; row["talking"] += r["status"] == "needs_tune"; row["extra_without_music"] += r["status"] != "ready" and c["status"] == "ready"
            if r["status"] == "ready" == c["status"]: cut = float(w[6]) - .1 if w.startswith("first") else 20.; s = score(n, T, hum, w, cut); val[hum].append(s); fall[hum].append(score(n, T, hum, "clean", cut) - s); row["key_same"].append(r["key"] == c["key"])
        m = lambda q: round(float(np.mean(q)), 1) if q else None; row.update(right_sung=m(val[False]), right_hum=m(val[True]), fall_sung=m(fall[False]), fall_hum=m(fall[True]), key_same=round(100 * float(np.mean(row["key_same"] or [0]))), n=(len(val[False]), len(val[True]))); row["good_enough"] = not row["crash"] and row["extra_without_music"] <= 2 and all(v is not None and v <= 10 for v in (row["fall_sung"], row["fall_hum"])); res[w] = row; print(f"{w:10s}", row)
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
def quiet():
    """repair 1: other recordings, clean and 30 dB down"""
    import voice_package as V, game_notes; tmp = Path(tempfile.mkdtemp()); f = OUT / "repair_quiet.json"; assert not f.is_file(), "already looked"; out = []
    for n in (1, 3, 6, 8, 10, 13, 14, 18):
        T = [np.c_[q[:, 0], 12 * np.log2(q[:, 1] / 440) + 69] for a in ("A1", "A2") for q in [np.loadtxt(VOC / f"Annotations/Notes/vocadito_{n}_notes{a}.csv", delimiter=",", ndmin=2)]]; x, sr = sf.read(VOC / f"Audio/vocadito_{n}.wav"); x = x if x.ndim == 1 else x.mean(1); row = dict(n=n)
        for w in ("clean", "quiet"): sf.write(tmp / "a.wav", spoil(x, sr, w), sr, subtype="PCM_16"); p = V.make(tmp / "a.wav"); a = np.array([[q["on"], q["sung_midi"]] for q in p["notes"]], float).reshape(-1, 2); row[w] = dict(status=p["status"], notes_from=p.get("notes_from"), right=round(float(np.mean([f1(a, t[t[:, 0] < 20], False) for t in T])), 1))
        out.append(row); print(row, flush=True)
    game_notes.close(); ok = [r for r in out if r["quiet"]["status"] == r["clean"]["status"] == "ready"]; fall = float(np.mean([r["clean"]["right"] - r["quiet"]["right"] for r in ok])) if ok else 99.; f.write_text(json.dumps(out, indent=1)); m = sum(r["quiet"]["status"] == "ready" for r in out); print("music for", m, "of 8 | fall", round(fall, 1), "| PASS" if m >= 7 and fall <= 10 else "| FAIL")
if __name__ == "__main__": dict(run=run, report=report, quiet=quiet)[sys.argv[1]]()
