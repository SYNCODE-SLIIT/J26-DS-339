"""'Same hum': cuts of whole analysis steps against other cuts. python tools/idea_step.py PART OF | all"""
from idea_strict import *
MS = (20, 40, 10, 30, 13, 27)
def go(part, of):
    torch.set_num_threads(2); R = A.load(); Ms = []; F_ = [(f"T{f.stem.split('_')[2]}", f) for f in sorted((D / "build").glob("*.wav"))]; hu = {p.stem: p for i in (1, 2) for p in (W / f"datasets/humtrans_r{i}/audio").glob("*.wav")}; F_ += [(k[:3], hu[k]) for k in RD.ready("dev") if k in hu]; res = []; tmp = O / f"tmp_z{part}.wav"
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms]))
    for who_, f in F_[part::of]:
        x, sr = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = x[:int(19.9 * sr)]; o = []; hop = None
        for ms in (0, *MS):
            s = round(ms * sr / 1000) / sr; sf.write(tmp, x[round(ms * sr / 1000):], sr, subtype="FLOAT"); y, _, t, f0, v = S._load_voice(tmp, "sing"); hop = float(np.median(np.diff(t))); X = H.features(y, sr, t, f0, v); X = X[:len(X) // 2 * 2].astype(np.float32)
            with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(X)[None]))[0].numpy() for M, _ in Ms], 0)
            N = H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), t, f0, v, frame_energy_db(y, sr, t)); c = None
            if len(N) >= 5: b = R.judge(N)["beats"][0]; c = decode(N, KJ.KEYS[int(chances(R, N).argmax())], (b["tempo_bpm"], b["first_beat_s"]))
            if ms == 0:
                if c is None: break
                T = np.arange(N[0]["on"], N[-1]["off"], .05); c0 = c(T); continue
            o.append(float(np.mean(SHARE[c(T - s), c0] < 2)) if c else 1.)
        if len(o) == len(MS): res.append(dict(who=who_, sr=sr, hop=hop, o=o))
    tmp.unlink(missing_ok=True); (O / f"step_{part}.json").write_text(json.dumps(res)); print("step", part, len(res), flush=True)
def show():
    L = [r for p in sorted(O.glob("step_?.json")) for r in json.loads(p.read_text())]; print("pitch step (s)", sorted({(r["sr"], round(r["hop"], 5)) for r in L}))
    for n, t in (("untrained", True), ("good hummers", False)): ws = sorted({r["who"] for r in L if (r["who"][0] == "T") == t}); m = 100 * np.mean([np.mean([r["o"] for r in L if r["who"] == w], 0) for w in ws], 0); print(n, "serious change, % of time:", {f"{a} ms": round(float(b), 1) for a, b in zip(MS, m)}, "whole steps", m[:2].mean().round(1), "others", m[2:].mean().round(1))
if __name__ == "__main__": show() if sys.argv[1] == "all" else go(int(sys.argv[1]), int(sys.argv[2]))
