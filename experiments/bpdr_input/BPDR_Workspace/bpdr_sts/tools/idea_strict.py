"""Strict check of 'same hum twice'. python tools/idea_strict.py PART OF | all"""
from race_key import *
from bpdr_sts.hum_tune import pick_chords
O = OUT / "ideas"; TRI = np.array([[(n - c % 12) % 12 in ((0, 3, 7) if c >= 12 else (0, 4, 7)) for n in range(12)] for c in range(24)]); SHARE = TRI.astype(int) @ TRI.T.astype(int)
def decode(N, kh, bh):
    try: q = read_hum(N, key_hint=kh, beat_hint=bh)
    except HumError: return None
    sec = 60 / q["tempo_bpm"]; first = N[0]["on"] - q["versions"]["close"][0]["beat"] * sec; ch = pick_chords(q["versions"]["song"], q["key_pc"], q["mode"]); return lambda x: np.array([(ch[i][2] + q["key_pc"]) % 12 + 12 * (ch[i][3] == "m") for i in np.clip(((x - first) / sec // 4).astype(int), 0, len(ch) - 1)])
def public(y, sr):
    import librosa
    z = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=22050) if sr != 22050 else y; bpm, bt = librosa.beat.beat_track(y=z, sr=22050, units="time"); c = librosa.feature.chroma_cqt(y=z, sr=22050).mean(1); c = c - c.mean(); return float(np.atleast_1d(bpm)[0]), bt, int(np.argmax([np.dot(np.roll(KS[m == "minor"], k), c) for k, m in KJ.KEYS]))
def work(part, of):
    torch.set_num_threads(2); R = A.load(); Ms = []; F_ = [(f"T{f.stem.split('_')[2]}", f) for f in sorted((D / "build").glob("*.wav"))]; hu = {p.stem: p for i in (1, 2) for p in (W / f"datasets/humtrans_r{i}/audio").glob("*.wav")}; F_ += [(k[:3], hu[k]) for k in RD.ready("dev") if k in hu]; res = []
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms])); tmp = O / f"tmp_s{part}.wav"
    def hear(y, sr):
        sf.write(tmp, y.astype(np.float32), sr, subtype="FLOAT"); y, _, t, f, v = S._load_voice(tmp, "sing"); X = H.features(y, sr, t, f, v); X = X[:len(X) // 2 * 2].astype(np.float32)
        with torch.no_grad(): return np.mean([torch.sigmoid(M(torch.from_numpy(X)[None]))[0].numpy() for M, _ in Ms], 0), t, f, np.asarray(v, bool), frame_energy_db(y, sr, t)
    def answer(h):
        N = H.with_pitch(H.to_notes(h[0][:, 0], h[0][:, 1], cut), *h[1:])
        if len(N) < 5: return None
        g = R.judge(N); b = g["beats"][0]; return N, KJ.KEYS[int(chances(R, N).argmax())], (b["tempo_bpm"], b["first_beat_s"]), chances(R, N)
    for who_, f in F_[part::of]:
        x, sr = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = x[:int(19.9 * sr)]; rng = np.random.default_rng(len(res) + 1000 * part); rms = np.sqrt(np.mean(x ** 2)); V = [("same", 0, x)]
        for _ in range(2): n = int(rng.uniform(.010, .045) * sr); V.append(("cut", n / sr, x[n:])); V.append(("noise", 0, x + rng.normal(0, 1e-3 * rms, len(x))))
        V.append(("quieter", 0, x * 10 ** (-1 / 20))); h0 = hear(x, sr); a0 = answer(h0)
        if a0 is None: continue
        T = np.arange(a0[0][0]["on"], a0[0][-1]["off"], .05); c0 = decode(*a0[:3])
        if c0 is None: continue
        c0 = c0(T); r = dict(who=who_, q=f.stem, rows=[], pub=[]); P0 = public(x, sr); cmp = lambda c: (float(np.mean(c != c0)), float(np.mean(SHARE[c, c0] < 2)))
        for n, s, y in V:
            h = hear(y, sr); a = answer(h); P = public(y, sr); r["pub"].append((n, abs(np.log2(max(P[0], 1) / max(P0[0], 1))) > .06, P[2] != P0[2], float(np.mean([np.min(np.abs(P0[1] - (b + s))) > .07 for b in P[1]])) if len(P[1]) and len(P0[1]) else 1.))
            if a is None: r["rows"].append((n, [(1., 1.)] * 4)); continue
            k0, b0 = a0[1], (a0[2][0], a0[2][1] - s); o = []
            for kh, bh in ((a[1], a[2]), (k0, a[2]), (a[1], b0), (k0, b0)): c = decode(a[0], kh, bh); o.append(cmp(c(T - s)) if c else (1., 1.))
            r["rows"].append((n, o))
        # strong simple fix: 4 offsets averaged, decoded once, two separate groups
        G2 = []
        for g in range(2):
            hs = []; tg = h0[1]; pg = np.arange(len(h0[0])) * .02
            for _ in range(4): n = int(rng.uniform(.005, .045) * sr); h = hear(x[n:], sr); s = n / sr; tp = np.arange(len(h[0])) * .02 + s; hs.append((np.stack([np.interp(pg, tp, h[0][:, j]) for j in (0, 1)], 1), np.interp(tg, h[1] + s, np.nan_to_num(h[2])), np.interp(tg, h[1] + s, h[3].astype(float)), np.interp(tg, h[1] + s, h[4]), h))
            v = np.mean([q[2] for q in hs], 0) > .5; f_ = np.array([np.median([q[1][i] for q in hs if q[2][i] > .99] or [0.]) for i in range(len(tg))]); N = H.with_pitch(H.to_notes(*np.mean([q[0] for q in hs], 0).T, cut), tg, f_, v & (f_ > 0), np.mean([q[3] for q in hs], 0)); ch = [z[3] for z in (answer(q[4]) for q in hs) if z]
            if len(N) < 5: G2.append(None); continue
            b = R.judge(N)["beats"][0]; c = decode(N, KJ.KEYS[int(np.mean(ch + [chances(R, N)], 0).argmax())], (b["tempo_bpm"], b["first_beat_s"])); G2.append(c(T) if c else None)
        r["fix"] = (float(np.mean(G2[0] != G2[1])), float(np.mean(SHARE[G2[0], G2[1]] < 2))) if G2[0] is not None and G2[1] is not None else (1., 1.); res.append(r)
    tmp.unlink(missing_ok=True); (O / f"strict_{part}.json").write_text(json.dumps(res, default=float)); print(part, len(res))
def report():
    L = [r for p in sorted(O.glob("strict_?.json")) for r in json.loads(p.read_text())]
    for name, t in (("UNTRAINED SINGERS", True), ("GOOD HUMMERS", False)):
        Q = [r for r in L if (r["who"][0] == "T") == t]; ws = sorted({r["who"] for r in Q}); av = lambda f: 100 * np.mean([np.mean([f(r) for r in Q if r["who"] == w]) for w in ws]); print(f"\n{name}: {len(Q)} recordings, {len(ws)} people\n change    any chord  serious | serious with: same key / same beat / both same")
        for n in ("same", "cut", "noise", "quieter"): g = lambda i, j: av(lambda r: np.mean([o[i][j] for m, o in r["rows"] if m == n])); print(f"  {n:8s} {g(0, 0):7.1f} {g(0, 1):8.1f}  | {g(1, 1):5.1f} {g(2, 1):5.1f} {g(3, 1):5.1f}   || librosa: other tempo {av(lambda r: np.mean([p[1] for p in r['pub'] if p[0] == n])):.0f}% of copies, other key {av(lambda r: np.mean([p[2] for p in r['pub'] if p[0] == n])):.0f}%, beats moved over 70 ms {av(lambda r: np.mean([p[3] for p in r['pub'] if p[0] == n])):.0f}%")
        one = [av(lambda r: np.mean([o[0][j] for m, o in r["rows"] if m == "cut"])) for j in (0, 1)]; print(f"  strong simple fix, group against group: any chord {av(lambda r: r['fix'][0]):.1f}, serious {av(lambda r: r['fix'][1]):.1f} (one copy, cut: {one[0]:.1f}, {one[1]:.1f})")
if __name__ == "__main__": report() if sys.argv[1] == "all" else work(int(sys.argv[1]), int(sys.argv[2]))
