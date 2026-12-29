"""Final test of the hand-over component on 20 singers never used for it. Rules: declarations/component1_song_test.json. One run, one look.
python tools/final_song_test.py declare | run PART OF | score"""
import csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import hand_over as H
D = R.parent / "datasets/vocalset_songs"; O = R / "results/component1_song_test"; DECL = R / "declarations/component1_song_test.json"; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); EXT = ("extended_4", "extended_1", "extended_2", "extended_3")
CODE = ["tools/hand_over.py", "tools/final_song_test.py", "tools/voice_package.py", "tools/reader_ceiling.py", "tools/reader_transfer_lite.py", "src/bpdr_sts/hum_reader.py", "src/bpdr_sts/voice_kind.py", "src/bpdr_sts/decomposition.py", "src/bpdr_sts/preprocess.py", "src/bpdr_sts/note_repair.py", *(f"results/race/finder_{i}.pt" for i in (1, 2, 3))]
HIS = sorted((R.parents[3] / "src/melody_understanding").glob("*.py"))
def frozen():
    d = json.loads(DECL.read_text(encoding="utf-8")); bad = [f for f, h in d["sha256"].items() if sha(R / f) != h] + [f for f, h in d["next_part_sha256"].items() if sha(R.parents[3] / "src/melody_understanding" / f) != h]
    if bad: sys.exit(f"changed after the declaration: {bad}")
def files(): return sorted(p.stem for p in (D / "audio").glob("*.wav") if (D / "labels/extended_4" / f"{p.stem}.csv").is_file())
def labels(k, e, end):
    out = []
    for r in csv.reader(open(D / "labels" / e / f"{k}.csv", encoding="utf-8-sig")):
        if len(r) > 11 and r[4].strip() == "Sound" and r[11].strip():
            a, b, m = float(r[1]), float(r[2]), float(r[11])
            if (a + b) / 2 < end: out.append([a, b - a, round(m)])
    return np.array(out, float).reshape(-1, 3)
def run(i, m):
    from reader_transfer_lite import half_window
    frozen()
    for k in files()[i::m]:
        p = O / f"{k}.json"
        if p.is_file(): continue
        t = time.time(); d = O / "files" / k; d.mkdir(parents=True, exist_ok=True); x, sr = sf.read(D / "audio" / f"{k}.wav", always_2d=True); sf.write(d / "input.wav", x[: 20 * sr], sr); q = H.prepare(d / "input.wav", d); x, sr = sf.read(d / "input.wav", always_2d=True); x = x[:, int(np.argmax((x ** 2).mean(0)))]
        from math import gcd; from scipy.signal import resample_poly
        g = gcd(sr, H.SR); n = round(len(x) * H.SR / sr); y = resample_poly(x, H.SR // g, sr // g); y = np.pad(y, (0, max(0, n - len(y))))[:n]; y = y * min(1., .98 / np.abs(y).max()); s = q["private"]; read = {}
        if q["accepted_audio"] and "read_before" in s:
            T = np.array(s["inside_notes"]); a = np.array(s["read_before"]).reshape(-1, 3); read["recording as it is"], read["component"] = a, H.next_reader(sf.read(q["accepted_audio"])[0]); c = {z["at"]: (-z["softer_db"] / 18 if z["side"] == "before" else z["softer_db"] / 12) for z in q["changes"]}; kn = np.array([c.get(round(float(v), 3), 0.) for v in T[:, 0]]); read["same changes, wrong places"] = H.next_reader(y * H.gain(np.random.default_rng(0).permutation(kn), T[:, 0], n)); e = H.errors(a, T); one = np.where(np.abs(e) < 1, -np.sign(e) * .5 * (np.abs(e) > .025), 0); read["one fixed change, no loop"] = H.next_reader(y * H.gain(one, T[:, 0], n)); keep = H.DB_B, H.DB_A; H.DB_B, H.DB_A = 12., 8.
            try: z, kg, _, now = H.shape(y, T)
            finally: H.DB_B, H.DB_A = keep
            read["component, gentle 12/8 dB"] = now
        else: a = H.next_reader(y); read = {w: a for w in ("recording as it is", "component", "same changes, wrong places", "one fixed change, no loop", "component, gentle 12/8 dB")}
        read["(his reader with half the window, recording as it is)"] = half_window(y, H.SR); p.write_text(json.dumps(dict(k=k, seconds=n / H.SR, status=q["handoff_status"], voice=q.get("voice"), message=q["message"], part=q.get("part_changed", 0.), read={w: np.asarray(v).tolist() for w, v in read.items()}))); print(k, q["handoff_status"], round(time.time() - t), "s", flush=True)
def score():
    from reader_ceiling import f1
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    frozen(); K = files(); Q = [json.loads((O / f"{k}.json").read_text()) for k in K]; who = np.array([k.split("_")[0] for k in K]); u = np.unique(who); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); by = lambda v, ok=None: np.array([np.asarray(v)[(who == w) if ok is None else (who == w) & ok].mean() for w in u]); ci = lambda d: np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1).tolist(); W = list(Q[0]["read"]); res = dict(clips=len(K), singers=len(u), status={s: sum(q["status"] == s for q in Q) for s in {q["status"] for q in Q}}, part_changed=round(float(np.mean([q["part"] for q in Q])), 3))
    def hit(a, l): return match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0
    for e in EXT:
        L = [labels(k, e, q["seconds"]) for k, q in zip(K, Q)]; ok = np.array([len(l) > 2 for l in L]); A = {w: [np.array(q["read"][w]).reshape(-1, 3) for q in Q] for w in W}; F = {w: by([f1(a, l) for a, l in zip(A[w], L)], ok) for w in W}; S = {w: by([f1(a, l, pitch=False) for a, l in zip(A[w], L)], ok) for w in W}; o = "recording as it is"; r = res[e] = dict(usable=int(ok.sum()), notes=int(sum(map(len, L))))
        for w in W:
            d = F[w] - F[o]; h = b = 0
            for a, a0, l, g in zip(A[w], A[o], L, ok):
                if g: P, N = hit(a, l), hit(a0, l); h += int((P & ~N).sum()); b += int((N & ~P).sum())
            r[w] = dict(start_and_pitch=round(F[w].mean(), 1), starts=round(S[w].mean(), 1), gain=round(d.mean(), 1), range=ci(d), singers_up=int((d > 0).sum()), singers_down=int((d < 0).sum()), helped=h, harmed=b)
        d = F["component"] - F["same changes, wrong places"]; r["component minus wrong places"] = [round(d.mean(), 1), ci(d)]
    m = res["extended_4"]; c = m["component"]; res["PASSED"] = bool(c["gain"] >= 5 and c["range"][0] > 0 and c["helped"] >= 3 * c["harmed"] and m["component minus wrong places"][1][0] > 0); (O / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
def declare():
    if DECL.is_file(): sys.exit("already declared")
    DECL.write_text(json.dumps(dict(experiment_id="component1_song_test", declared=time.strftime("%Y-%m-%d %H:%M"), before="no label of these song clips opened, no reading of them made", data="VocalSet song clips (row, caro, dona; straight and vibrato), 20 trained singers, CC BY 4.0; note times of Annotated-VocalSet, CC BY 4.0; first 20 s", component="tools/hand_over.py as it is, his analyze_vocal unchanged", main="labels extended_4 (start in the middle of the slide); F1 of start within 50 ms and same semitone, mean by singer", PASS="gain at least 5 points AND its 95% range (singers resampled 4000 times, seed 0) above 0 AND at least 3 notes helped for each harmed AND better than the same changes at wrong places with the range above 0", also=["12/8 dB version (kept ready in case people dislike the sound of 18/12)", "one fixed change without the loop", "starts only", "the three other label versions", "his reader with half the window on the untouched recording, for honesty: a changed reader may be better than our repair"], rules=["a refused recording is handed on unchanged in the score and counted", "clips with fewer than 3 labelled notes are left out for all", "a crash may be repaired only before a score is shown", "no tuning after the result"], limits=["trained singers, three known songs", "labels are half automatic, from a pitch line, then checked by hand by their makers", "our own notes steer where the loudness changes"], files=len(files()), sha256={f: sha(R / f) for f in CODE}, next_part_sha256={p.name: sha(p) for p in HIS}), indent=1), encoding="utf-8"); print("declared", len(files()), "clips")
if __name__ == "__main__": {"declare": declare, "run": lambda: run(int(sys.argv[2]), int(sys.argv[3])), "score": score}[sys.argv[1]]()
