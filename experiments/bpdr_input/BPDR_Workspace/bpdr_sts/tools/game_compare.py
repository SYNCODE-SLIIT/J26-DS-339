"""GAME (public voice-to-notes model) against our finder, same key and beat judges. python tools/game_compare.py GAME_DIR"""
import csv, sys
from race_key import *
import race_finder as RF, train_reader as TR
def read(p, h):
    """GAME csv -> notes like ours. Loudness comes from the recording."""
    out = []
    for r in csv.DictReader(open(p, encoding="utf8")):
        a, b, m = float(r["onset"]), float(r["offset"]), float(r["pitch"]); i, j = np.searchsorted(h["t"], [a, b]); out.append(dict(on=a, off=b, cents=100 * (m - 69), db=float(np.max(h["e"][i:max(j, i + 1)])) if i < len(h["e"]) else -60.))
    return [n for n in out if n["off"] > n["on"]]
def main(G):
    torch.set_num_threads(4); R = A.load(); Hd = heard(); Ms = []
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms]))
    def ours(h):
        with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(h["x"].astype(np.float32))[None]))[0].numpy() for M, _ in Ms], 0)
        return H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), h["t"], h["f"], h["v"], h["e"])
    def starts(N, h):       # GAME's note edges with our pitch
        return H.with_pitch([[n["on"], n["off"]] for n in N], h["t"], h["f"], h["v"], h["e"])
    WAYS = {"ours": lambda h, g: ours(h), "GAME": lambda h, g: read(g, h), "GAME edges, our pitch": lambda h, g: starts(read(g, h), h)}; Z = {}; P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]
    for r in P:
        h = Hd[r["q"]]; g = G / "out_build" / f"{r['q']}.csv"; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); t = t[ok]; T = np.array(r["true"], float)[ok]; WR = [np.array(w["true"], float)[ok] for w in r["decoys"]]
        for n, f in WAYS.items():
            N = f(h, g); y = hold(t, *play(R, N, int(chances(R, N).argmax()))) if len(N) >= 5 else np.full(len(t), np.nan); y0 = hold(t, *play(R, N, 0, False)) if len(N) >= 5 else y; u, u0 = right(y, T).mean(), right(y0, T).mean(); Z.setdefault(n, []).append((r["s"], u, u - np.mean([right(y, q).mean() for q in WR]), u0 - np.mean([right(y0, q).mean() for q in WR]), np.mean(~np.isfinite(np.array(y, float)))))
    ss = np.array([z[0] for z in Z["ours"]]); rng = np.random.default_rng(0)
    for n, z in Z.items():
        v = 100 * np.array([q[1:] for q in z], float); m = lambda x: np.mean([x[ss == s].mean(0) for s in np.unique(ss)], 0); print(f"{n:24s} untrained: right {m(v)[0]:.1f} LIFT {m(v)[1]:.1f} lift without key {m(v)[2]:.1f} silent {m(v)[3]:.1f} | by singer {[round(float(v[ss == s, 1].mean()), 1) for s in np.unique(ss)]}")
        if n != "ours": d = v[:, 1] - 100 * np.array([q[2] for q in Z["ours"]]); print("   lift minus ours", np.round(np.r_[m(d), np.percentile(np.mean([d[ss == s][rng.integers(0, (ss == s).sum(), (4000, (ss == s).sum()))].mean(1) for s in np.unique(ss)], 0), [2.5, 97.5])], 1))
    V = [RF.clip(n) for n in RF.HELD]; L = [TR.load(k) for k in RD.ready("dev")]; S_, HU = {}, {}
    for n, f in WAYS.items():
        S_[n] = 100 * np.array([np.mean([RF.scores([q["on"] for q in f(r, G / "out_voc" / f"vocadito_{r['n']}.csv")], T)[0] for T in r["T"]]) for r in V]); HU[n] = 100 * np.array([TR.rate(r, f(r, G / "out_hum" / f"{r['k']}.csv"))[:2] for r in L if (G / "out_hum" / f"{r['k']}.csv").is_file()]); print(f"{n:24s} new singers: note starts F1 {S_[n].mean():.1f} | hums ({len(HU[n])}): right notes {HU[n][:, 0].mean():.1f}, starts {HU[n][:, 1].mean():.1f}")
    for n in list(WAYS)[1:]:
        for nm, d in (("note starts, new singers", S_[n] - S_["ours"]), ("right notes, hums", (HU[n] - HU["ours"])[:, 0])): print(f"   {n} minus ours, {nm}", np.round(np.r_[d.mean(), np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])], 1))
from pathlib import Path
main(Path(sys.argv[1]))
