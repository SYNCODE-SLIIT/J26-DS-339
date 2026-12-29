"""Gain of the 1.2 loop for readers with different listening windows (the next component's own code, read only). Rule in PLAN.md.
python tools/window_study.py time | run PART OF | score"""
from second_reader import *
import second_reader as SR2
O7 = R / "results/window_study"; O7.mkdir(exist_ok=True); W = (1024, 2048, 4096, 8192)
def reader(frame):
    H._next_part()
    from melody_understanding.audio import prepare_audio
    from melody_understanding.features import extract_features, segment_notes
    def r(x):
        with tempfile.TemporaryDirectory() as d: p = Path(d) / "a.wav"; sf.write(p, x, H.SR, subtype="PCM_16"); a = prepare_audio(p, trim=False)
        return AR([[q["onset_s"], q["duration_s"], q["pitch_midi"]] for q in segment_notes(extract_features(a, frame_length=frame), a.source_duration_s)])
    return r
def run7(i, m):
    for p in sorted(C.glob("*.json"))[i::m]:
        f = O7 / p.name
        if f.is_file(): continue
        q = json.loads(p.read_text()); x = load(q); T = AR(q["inside"]); out = {}
        for w in W: _, _, a, b = H.shape(x, T, reader(w)); out[str(w)] = [a.tolist(), b.tolist()]
        f.write_text(json.dumps(out))
def score7():
    whole = lambda T: np.c_[AR(T)[:, :2], np.round(AR(T)[:, 2])]; r = np.random.default_rng(0); res = {}; SR2.VOICE = {}
    Q = []
    for p in sorted(O7.glob("*_*.json")): b = json.loads((O5 / p.name).read_text()); Q.append({**json.loads((C / p.name).read_text()), **json.loads(p.read_text()), "Basic Pitch": [b["before"], b["after"]]})
    for kind in ("hum", "sung"):
        Z = [q for q in Q if q["kind"] == kind]; P = sorted({person(q) for q in Z}); G = {}; print(f"\n{kind}: {len(Z)} recordings, {len(P)} people")
        for w in [str(v) for v in W] + ["Basic Pitch"]:
            F = lambda j: np.array([np.mean([f1(whole(q[w][j]), whole(l)) for l in q["labels"]]) for q in Z]); u, v = F(0), F(1); G[w] = np.array([(v - u)[[person(q) == p for q in Z]].mean() for p in P]); I = r.integers(0, len(P), (4000, len(P))); ci = lambda e: np.percentile(e[I].mean(1), [2.5, 97.5]).round(1).tolist(); off = []
            for q in Z: e = np.abs(H.errors(AR(q[w][0]), AR(q["inside"]))); off.append(100 * np.mean((e > .03) & (e < 1)))
            res[f"{kind} {w}"] = [float(u.mean()), float(v.mean()), float(G[w].mean()), ci(G[w]), float(np.mean(off))]; print(f"  window {w:12s} {u.mean():5.1f} to {v.mean():5.1f} | gain by person {G[w].mean():+5.1f} {ci(G[w])} | before, without labels: {np.mean(off):4.1f}% of our notes start 30 to 250 ms off")
        for a, b in (("4096", "2048"), ("8192", "2048"), ("8192", "4096")): e = G[a] - G[b]; res[f"{kind} {a}-{b}"] = [float(e.mean()), ci(e)]; print(f"  gain at {a} minus gain at {b}: {e.mean():+.1f} {ci(e)}")
    (O7 / "result.txt").write_text(json.dumps(res, indent=1))
if __name__ == "__main__":
    if sys.argv[1] == "time":
        q = json.loads(sorted(C.glob("*.json"))[0].read_text()); x = load(q)
        for w in W: t = time.time(); n = reader(w)(x); print(w, round(time.time() - t, 2), "s", len(n), n[:3].round(2).tolist())
        print("same as the real one:", np.array_equal(reader(4096)(x), H.next_reader(x)))
    elif sys.argv[1] == "run": run7(int(sys.argv[2]), int(sys.argv[3]))
    else: score7()
