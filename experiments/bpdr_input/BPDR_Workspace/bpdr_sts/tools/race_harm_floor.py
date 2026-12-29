"""How much does today's app 'break' against ITSELF when 30 ms of the start is cut and very soft noise (-60 dB of the voice) is added? And run 1 of A against run 2? python tools/race_harm_floor.py"""
from race_key import *
torch.set_num_threads(5); R = A.load(); Hd = heard(); P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; Ms = []; W_ = []; V_ = []
for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
files = {f.stem: f for f in (D / "build").glob("*.wav")}; br = lambda a, u: (a & ~u).sum() / max(1, a.sum())
for r in P:
    h = Hd[r["q"]]; t = np.array(r["t"]); ok = np.isfinite(np.array(r["sung"], float)); t = t[ok]; T = np.array(r["true"], float)[ok]; N = notes(R.finder, h, R.cut)
    if len(N) < 5: continue
    x, sr = sf.read(files[r["q"]], dtype="float32"); cutn = int(.03 * sr); y = x[cutn:] + np.random.default_rng(1).normal(0, 1e-3 * np.sqrt(np.mean(x ** 2)), len(x) - cutn).astype(np.float32); f = OUT / "tmp_floor.wav"; sf.write(f, y, sr, subtype="FLOAT")
    y, sr, tt, f0, v = S._load_voice(f, "sing"); N2 = R.notes(y, sr, tt, f0, v, frame_energy_db(y, sr, tt))
    a = right(hold(t, *in_app(N, R)), T); u = right(hold(t - .03, *in_app(N2, R)), T); W_.append((r["s"], br(a, u), br(u, a))); z = [right(hold(t, *in_app(notes(M, h, c), R)), T) for M, c in Ms]; V_.append((r["s"], np.mean([br(z[i], z[j]) for i in range(3) for j in range(3) if i != j])))
(OUT / "tmp_floor.wav").unlink(); g = lambda L, i: round(100 * float(np.mean([np.mean([x[i] for x in L if x[0] == s]) for s in SPLIT["build"]])), 1)
print("today's app against itself after an unhearable change: broken", g(W_, 1), "and the other way", g(W_, 2), "| recordings with more than 2%:", sum(x[1] > .02 for x in W_), "of", len(W_)); print("one run of A against another run of A: broken", g(V_, 1))
