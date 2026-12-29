"""Key guess for singing, fixed list K0-K3 and the perfect key as a ceiling. python tools/race_key.py"""
from race_compare import *
from bpdr_sts import key_judge as KJ, beat_judge as BJ
from bpdr_sts.hum_tune import MAJOR, MINOR
KS = [np.array(q) - np.mean(q) for q in ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])]
SC = [{(k + s) % 12 for s in (MAJOR if m == "major" else MINOR)} for k, m in KJ.KEYS]

def chances(R, N):
    N = N[:400]
    with torch.no_grad(): return np.mean([torch.softmax(m(torch.from_numpy(KJ.views(N))[None], torch.ones(1, len(N))), 1)[0].numpy() for m in R.keys], 0)
def song_key(T): h = np.bincount(T[:, 2].astype(int) % 12, np.minimum(T[:, 1], 2), 12); h = h - h.mean(); return int(np.argmax([np.dot(np.roll(KS[m == "minor"], k), h) for k, m in KJ.KEYS]))

def play(R, N, k, snap=True):
    m = np.array([n["cents"] for n in N]) / 100 + 69; on, off = [n["on"] for n in N], [n["off"] for n in N]
    if not snap: return on, off, np.round(m + tuning(m))
    b = R.judge(N)["beats"][0]
    try: tune = read_hum(N, key_hint=KJ.KEYS[k], beat_hint=(b["tempo_bpm"], b["first_beat_s"]))["versions"]["song"]
    except HumError: return [], [], []
    return on, off, [int(n["midi"]) for n in tune]

def main():
    torch.set_num_threads(5); R = A.load(); Hd = heard(); G_ = tunes(); P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; Ms = []
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms])); rows = []; keys = []
    for r in P:
        h = Hd[r["q"]]; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); c, t = c[ok], t[ok]; T = np.array(r["true"], float)[ok]; WR = [np.array(w["true"], float)[ok] for w in r["decoys"]]; seg = np.array(r["seg"])[ok]; Nt = notes(R.finder, h, R.cut)
        with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(h["x"].astype(np.float32))[None]))[0].numpy() for M, _ in Ms], 0)
        N = H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), h["t"], h["f"], h["v"], h["e"]); base = hold(t, *in_app(Nt, R)) if len(Nt) >= 5 else np.full(len(t), np.nan); app = right(base, T)
        if len(N) < 5: print("too few", r["q"]); continue
        reads = [notes(M, h, q) for M, q in Ms] + [hum_notes(h["t"], h["f"], h["v"], h["e"])]; p0 = chances(R, N); p1 = np.mean([chances(R, q) for q in reads if len(q) >= 5], 0); f = tuning(c); pc = np.round(c + f).astype(int) % 12; fit = np.array([np.mean(np.where(np.isin(pc, list(s)), np.log(.9 / 7), np.log(.1 / 5))) for s in SC]); p2 = np.log(p1 + 1e-6) + .5 * len(N) * (fit - fit.max()); fm = tuning(np.array([n["cents"] for n in N]) / 100 + 69)
        tk = song_key(G_[r["song"]]); s_id = r["song"]; tn = np.round(T + fm); wr = G_[s_id]; hts = [x for x in range(12) if True]; pcs = np.unique((tn[np.isfinite(tn)]).astype(int) % 12); S_ = {int(q) % 12 for q in wr[:, 2]}
        # how far the singer is from the written height: line up the note classes that were matched
        cnt = np.bincount(tn.astype(int) % 12, minlength=12); wc = np.bincount(wr[:, 2].astype(int) % 12, np.minimum(wr[:, 1], 2), 12); sh = r.get("height"); k0, m0 = KJ.KEYS[tk]
        if sh is None: sh = int(np.argmax([np.dot(np.sqrt(np.roll(wc, x)), np.sqrt(cnt)) for x in range(12)]))
        true = KJ.KEYS.index(((k0 + sh) % 12, m0)); pick = dict(K0=int(p0.argmax()), K1=int(p1.argmax()), K2=int(p2.argmax()), perfect=true); out = {"today's app": base}
        for n, k in pick.items(): out[n] = hold(t, *play(R, N, k)); keys.append((n, len(SC[k] & SC[true]) == 7, r["s"]))
        out["K3"] = hold(t, *play(R, N, pick["K1"], p1.max() >= .7)); out["only rounded"] = hold(t, *play(R, N, 0, False)); bad = [q for q in np.unique(seg) if (seg == q).sum() >= 2 and abs(np.median((c - T)[seg == q])) > .5]
        for n, y in out.items(): u = right(y, T); rows.append((n, r["s"], [u.mean(), np.mean([right(y, w).mean() for w in WR]), np.mean([u[seg == q].mean() > .5 for q in bad]) if bad else np.nan, (app & ~u).sum() / max(1, app.sum())]))
    res = {}; print(f"{'':14s} right wrong  LIFT  fixed broken | lift by singer | right scale")
    for n in ("today's app", "K0", "K1", "K2", "K3", "only rounded", "perfect"):
        Z = {s: np.nanmean([x[2] for x in rows if x[0] == n and x[1] == s], 0) for s in SPLIT["build"]}; m = 100 * np.mean(list(Z.values()), 0); by = [round(float(100 * (z[0] - z[1])), 1) for z in Z.values()]; q = [x[1] for x in keys if x[0] == n]; res[n] = dict(right=m[0], wrong=m[1], lift=m[0] - m[1], fixed=m[2], broken=m[3], by=by, scale=100 * np.mean(q) if q else None); print(f"{n:14s} {m[0]:5.1f} {m[1]:5.1f} {m[0] - m[1]:5.1f} {m[2]:6.1f} {m[3]:6.1f} | {by} | {round(100 * np.mean(q)) if q else '-'}")
    (OUT / "key.json").write_text(json.dumps(res, indent=1, default=float))
if __name__ == "__main__": main()
