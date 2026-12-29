"""Untrained singers: does the imagined band help to choose the key? python tools/band_key.py"""
from race_key import *
import band_pilot as BP
def main():
    torch.set_num_threads(5); R = A.load(); Hd = heard(); G_ = tunes(); P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; Ms = []; B = BP.Band(); B.load_state_dict(torch.load(OUT / "ideas/bandmodel_5.pt", weights_only=True)); B.eval()
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms])); Z = {}; sc = {}
    for r in P:
        h = Hd[r["q"]]; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); c, t = c[ok], t[ok]; T = np.array(r["true"], float)[ok]; WR = [np.array(w["true"], float)[ok] for w in r["decoys"]]
        with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(h["x"].astype(np.float32))[None]))[0].numpy() for M, _ in Ms], 0)
        N = H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), h["t"], h["f"], h["v"], h["e"])
        if len(N) < 5: continue
        fm = tuning(np.array([n["cents"] for n in N]) / 100 + 69); X = BP.voice(h["t"], h["f"], h["v"], h["t"][-1] + BP.ST, fm); w = X[:, 12] > .2
        with torch.no_grad(): Q = torch.softmax(B(torch.from_numpy(X)[None]), 2)[0].numpy()[w].mean(0)
        co = lambda g: np.array([np.corrcoef(np.roll(KS[m == "minor"], k), g)[0, 1] for k, m in KJ.KEYS]); lp = np.log(chances(R, N) + 1e-6); s = X[w, :12].mean(0)
        tn = np.round(T + fm).astype(int) % 12; wr = G_[r["song"]]; wc = np.bincount(wr[:, 2].astype(int) % 12, np.minimum(wr[:, 1], 2), 12); cnt = np.bincount(tn, minlength=12); k0, m0 = KJ.KEYS[song_key(wr)]; sh = r.get("height"); sh = int(np.argmax([np.dot(np.sqrt(np.roll(wc, x)), np.sqrt(cnt)) for x in range(12)])) if sh is None else sh; true = KJ.KEYS.index(((k0 + sh) % 12, m0))
        for n, k in {"Key Judge": lp.argmax(), "Judge + sung notes": (lp + 10 * co(s)).argmax(), "JUDGE + BAND": (lp + 10 * co(Q)).argmax(), "band alone": co(Q).argmax(), "perfect": true}.items():
            y = hold(t, *play(R, N, int(k))); u = right(y, T).mean(); Z.setdefault(n, {}).setdefault(r["s"], []).append((u, u - np.mean([right(y, q).mean() for q in WR]))); sc.setdefault(n, []).append(len(SC[int(k)] & SC[true]) == 7)
    for n, q in Z.items(): m = 100 * np.array([np.mean(v, 0) for v in q.values()]); print(f"{n:20s} right {m[:, 0].mean():.1f} LIFT {m[:, 1].mean():.1f} by singer {m[:, 1].round(1).tolist()} right scale {100 * np.mean(sc[n]):.0f}%")
main()
