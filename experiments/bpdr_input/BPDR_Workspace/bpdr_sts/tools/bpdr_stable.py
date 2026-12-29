"""Is the BPDR model steadier? Same recording, 4 copies with 10 to 45 ms cut from the start. python tools/bpdr_stable.py PART OF | all"""
from race_key import *
O = OUT / "ideas"
def work(part, of):
    torch.set_num_threads(2); R = A.load(); F_ = [(f"T{f.stem.split('_')[2]}", f) for f in sorted((D / "build").glob("*.wav"))]; hu = {p.stem: p for i in (1, 2) for p in (W / f"datasets/humtrans_r{i}/audio").glob("*.wav")}; F_ += [(k[:3], hu[k]) for k in RD.ready("dev") if k in hu]; T_ = {}; res = []
    for a in TF.ARMS:
        for i in (1, 2, 3): M = G.Net(); M.load_state_dict(torch.load(OUT / f"tf_{a}_{i}.pt", weights_only=True)); T_[a, i] = M.eval()
    tmp = O / f"tmp_b{part}.wav"
    def hear(y, sr):
        sf.write(tmp, y.astype(np.float32), sr, subtype="FLOAT"); y, _, t, f, v = S._load_voice(tmp, "sing"); X = H.features(y, sr, t, f, v); h = dict(x=X[:len(X) // 2 * 2], t=t, f=f, v=np.asarray(v, bool), e=frame_energy_db(y, sr, t)); N = notes(R.finder, h, R.cut); v = h["v"] & (np.nan_to_num(f) > 0); return h, [[n["on"], n["off"]] for n in N] or [[0., 1.]], tuning(69 + 12 * np.log2(f[v] / 440))
    for who_, f in F_[part::of]:
        x, sr = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = x[:int(19.9 * sr)]; rng = np.random.default_rng(len(res) + 1000 * part); C = []
        for k in range(5): n = int(rng.uniform(.010, .045) * sr) if k else 0; C.append((n / sr, *hear(x[n:], sr)))
        v0 = C[0][1]["v"]; tt = C[0][1]["t"]; T = np.arange(.1, tt[-1] - .15, .05); T = T[v0[np.clip(np.searchsorted(tt, T), 0, len(tt) - 1)]]; Y = {}
        for (a, i), M in T_.items():
            q = []
            for s, h, E, tu in C:
                with torch.no_grad(): xx, pp, g, mid = G.grid(h, tu, E); m = M(TF.hide(torch.from_numpy(xx)[None], a), torch.from_numpy(pp)[None], torch.zeros(1, len(pp), dtype=torch.bool))[0].argmax(1).numpy() - G.W + mid
                q.append(m[np.clip(np.searchsorted(g, T - s) - 1, 0, len(g) - 1)])
            Y.setdefault(a, []).append(np.mean([np.mean(q[j] != q[0]) for j in range(1, 5)]))
        r_ = []
        for s, h, E, tu in C: r_.append(np.round(np.interp(T - s, h["t"], np.where(h["v"], 69 + 12 * np.log2(np.where(h["v"], h["f"], 440.) / 440), 0.)) + tu))
        res.append(dict(who=who_, q=f.stem, rounding=float(np.mean([np.mean(r_[j] != r_[0]) for j in range(1, 5)])), **{a: float(np.mean(y)) for a, y in Y.items()}))
    tmp.unlink(missing_ok=True); (O / f"bstable_{part}.json").write_text(json.dumps(res)); print(part, len(res))
def report():
    L = [r for p in sorted(O.glob("bstable_?.json")) for r in json.loads(p.read_text())]; ws = sorted({r["who"] for r in L}); m = {k: np.array([np.mean([r[k] for r in L if r["who"] == w]) for w in ws]) * 100 for k in (*TF.ARMS, "rounding")}; t = np.array([w[0] == "T" for w in ws]); rng = np.random.default_rng(0); ix = rng.integers(0, len(ws), (4000, len(ws))); print(len(L), "recordings", ws)
    for k, v in m.items(): print(f"{k:14s} another note: untrained {v[t].mean():.2f}% | good hummers {v[~t].mean():.2f}%")
    for c in ("both_readings", "no_edges"): d = m[c] - m["bpdr_rule1"]; print(f"BPDR less change than {c}: {d.mean():.2f} points", np.percentile(d[ix].mean(1), [2.5, 97.5]).round(2), "| relative: untrained", round(100 * (1 - m["bpdr_rule1"][t].mean() / m[c][t].mean())), "%, hummers", round(100 * (1 - m["bpdr_rule1"][~t].mean() / m[c][~t].mean())), "%")
if __name__ == "__main__": report() if sys.argv[1] == "all" else work(int(sys.argv[1]), int(sys.argv[2]))
