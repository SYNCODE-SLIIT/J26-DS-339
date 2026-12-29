"""Key on MIR-1K singers the band model never heard. python tools/band_key_mir.py PART OF | all"""
from race_key import *
import band_pilot as BP
O = OUT / "ideas"; RM = np.array([(k + 3 * (m == "minor")) % 12 for k, m in KJ.KEYS]); co = lambda g: np.array([np.corrcoef(np.roll(KS[m == "minor"], k), g)[0, 1] for k, m in KJ.KEYS])
def work(part, of):
    torch.set_num_threads(2); R = A.load(); L, g = BP.load(); F_ = BP.folds(L, g); Ms = []; res = []; tmp = O / f"tmp_k{part}.wav"
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms])); fo = {i: f for f, (te, _) in enumerate(F_) for i in te}; B = []
    for f in range(5): b = BP.Band(); b.load_state_dict(torch.load(O / f"bandmodel_{f}.pt", weights_only=True)); B.append(b.eval())
    for i in range(part, len(L), of):
        r = L[i]; x, sr = sf.read(BP.D / f"{r['k']}.wav", dtype="float32"); x = x[:, 1]; c = co(r["Y"][r["ok"]].mean(0)); true = int(RM[c.argmax()]); cl = np.array([c[RM == q].max() for q in range(12)]); sure = float(np.sort(cl)[-1] - np.sort(cl)[-2]); n = max(1, int(len(x) / sr // 20)); starts = np.unique(np.linspace(0, max(0, len(x) / sr - 20), min(n, 3)))
        for a in starts:
            sf.write(tmp, x[int(a * sr):int((a + 20) * sr)], sr, subtype="FLOAT")
            try: y, _, t, f, v = S._load_voice(tmp, "sing")
            except ValueError: continue
            X = H.features(y, sr, t, f, v); X = X[:len(X) // 2 * 2].astype(np.float32)
            with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(X)[None]))[0].numpy() for M, _ in Ms], 0)
            N = H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), t, f, v, frame_energy_db(y, sr, t))
            if len(N) < 5: continue
            fm = tuning(np.array([q["cents"] for q in N]) / 100 + 69); Z = BP.voice(t, f, v, t[-1] + BP.ST, fm); w = Z[:, 12] > .2
            with torch.no_grad(): Q = torch.softmax(B[fo[i]](torch.from_numpy(Z)[None]), 2)[0].numpy()[w].mean(0)
            lp = np.log(chances(R, N) + 1e-6); s = Z[w, :12].mean(0); res.append(dict(k=r["k"], who=r["who"], g=int(g[i]), sure=sure, off=abs(float(fm)), ok={n: bool(RM[int(k)] == true) for n, k in {"Key Judge": lp.argmax(), "sung notes alone": co(s).argmax(), "Judge + sung notes": (lp + 10 * co(s)).argmax(), "band alone": co(Q).argmax(), "JUDGE + BAND": (lp + 10 * co(Q)).argmax()}.items()}))
    tmp.unlink(missing_ok=True); (O / f"mirkey_{part}.json").write_text(json.dumps(res)); print(part, len(res), flush=True)
def report():
    L = [r for p in sorted(O.glob("mirkey_?.json")) for r in json.loads(p.read_text())]; g = np.array([r["g"] for r in L]); u = np.unique(g); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); C = np.array([(g == q).sum() for q in u]); V = {n: np.array([r["ok"][n] for r in L], float) for n in L[0]["ok"]}; ws = np.array([r["who"] for r in L]); hi = np.array([r["sure"] for r in L]) > .1
    print(len(L), "pieces,", len(set(ws)), "people,", len(u), "backings; clear-key pieces", int(hi.sum()))
    for n, v in V.items(): print(f"{n:20s} right key class {100 * v.mean():.1f}% | clear-key songs only {100 * v[hi].mean():.1f}%")
    for n in ("Key Judge", "Judge + sung notes", "sung notes alone"): d = V["JUDGE + BAND"] - V[n]; T = np.array([d[g == q].sum() for q in u]); w = [d[ws == q].mean() for q in np.unique(ws)]; print(f"band over {n}: {100 * d.mean():+.1f}", (100 * np.percentile(T[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])).round(1), "people better / same / worse", sum(q > 0 for q in w), sum(q == 0 for q in w), sum(q < 0 for q in w))
if __name__ == "__main__": report() if sys.argv[1] == "all" else work(int(sys.argv[1]), int(sys.argv[2]))
