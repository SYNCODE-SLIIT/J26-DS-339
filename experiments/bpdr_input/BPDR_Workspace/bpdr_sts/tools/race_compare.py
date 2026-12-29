"""All methods on the 4 build singers, scored apart. python tools/race_compare.py
Lift = score on the right song minus mean score on 7 wrong songs. Fixed = notes sung more than 50 cents off that come out right. Broken = time today's app has right and the method has wrong."""
import os, pickle
from race_strict import *
from race_finder import *
import race_transformer as TF, bpdr_gate2 as G
from bpdr_sts.hum_tune import read_hum, HumError
from scipy.signal import medfilt
import serve_review as S
G.LONG = 420; D = W / "datasets/tararira_qbh"

def heard():
    p = OUT / "heard.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    H_ = {}
    for s in SPLIT["build"]:
        for f in sorted((D / "build").glob(f"query_*_{s}_*.wav")): x, sr, t, f0, v = S._load_voice(f, "sing"); db = frame_energy_db(x, sr, t); X = H.features(x, sr, t, f0, v); H_[f.stem] = dict(s=s, x=X[:len(X) // 2 * 2], t=t, f=f0, v=np.asarray(v, bool), e=db)
    p.write_bytes(pickle.dumps(H_)); return H_

def in_app(N, R):
    """notes as the app would play them: its own key and beat"""
    if len(N) < 5: return [], [], []
    g = R.judge(N); k, b = g["keys"][0], g["beats"][0]
    try: tune = read_hum(N, key_hint=(k["key_pc"], k["mode"]), beat_hint=(b["tempo_bpm"], b["first_beat_s"]))["versions"]["song"]
    except HumError: return [], [], []
    return [n["on"] for n in N], [n["off"] for n in N], [int(n["midi"]) for n in tune]

def main():
    torch.set_num_threads(3); R = A.load(); Hd = heard(); P = [json.loads(p.read_text()) for p in sorted((OUT / "parts2").glob("*.json"))]; P = [r for r in P if r["cost"] < .9 * r["next"]]; F = {}; N_ = {}
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); F[p.stem[-1]] = (M.eval(), d["cut"])
    T_ = {}
    for a in TF.ARMS:
        for p in sorted(OUT.glob(f"tf_{a}_?.pt")): M = G.Net(); M.load_state_dict(torch.load(p, weights_only=True)); T_[a, p.stem[-1]] = M.eval()
    rows = []
    for r in P:
        h = Hd[r["q"]]; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); c, t = c[ok], t[ok]; f = tuning(c); T = np.array(r["true"], float)[ok]; WR = [np.array(w["true"], float)[ok] for w in r["decoys"]]; seg = np.array(r["seg"])[ok]; out = {}
        reads = {"today": [notes(R.finder, h, R.cut)], "rules": [hum_notes(h["t"], h["f"], h["v"], h["e"])], "A finder": [notes(*((m, h, cut))) for m, cut in F.values()]}
        for k, L in reads.items():
            out[("today's app" if k == "today" else k + ", in app")] = [hold(t, *q) if len(q[0]) else np.full(len(t), np.nan) for q in (in_app(N, R) for N in L)]; out[k + ", rounded"] = [hold(t, [n["on"] for n in N], [n["off"] for n in N], np.round([69 + n["cents"] / 100 + f for n in N])) if N else np.full(len(t), np.nan) for N in L]
        out["every step, rounded"] = [np.round(medfilt(c, 5) + f)]
        base = reads["today"][0]; E = [[n["on"], n["off"]] for n in base] or [[0., 1.]]
        for (a, sd), M in T_.items():
            with torch.no_grad(): x, p, g, mid = G.grid(h, f, E); m = M(TF.hide(torch.from_numpy(x)[None], a), torch.from_numpy(p)[None], torch.zeros(1, len(p), dtype=torch.bool))[0].argmax(1).numpy() - G.W + mid
            out.setdefault(a, []).append(m[np.clip(np.searchsorted(g, t) - 1, 0, len(g) - 1)].astype(float))
        app = right(out["today's app"][0], T); bad = [q for q in np.unique(seg) if (seg == q).sum() >= 2 and abs(np.median((c - T)[seg == q])) > .5]
        for k, L in out.items():
            if not L: continue
            z = []
            for y in L: u = right(y, T); z.append([u.mean(), np.mean([right(y, w).mean() for w in WR]), np.isnan(y).mean(), np.mean([u[seg == q].mean() > .5 for q in bad]) if bad else np.nan, (app & ~u).sum() / max(1, app.sum())])
            rows.append((k, r["s"], np.nanmean(z, 0)))
    ks = list(dict.fromkeys(x[0] for x in rows)); res = {}; print(f"{len(P)} recordings\n{'method':26s} right  wrong song  LIFT  silent  fixed  broken | lift by singer")
    for k in ks:
        Z = {s: np.nanmean([x[2] for x in rows if x[0] == k and x[1] == s], 0) for s in SPLIT["build"]}; m = np.mean(list(Z.values()), 0) * 100; by = {s: float(100 * (z[0] - z[1])) for s, z in Z.items()}; res[k] = dict(right=m[0], wrong=m[1], lift=m[0] - m[1], silent=m[2], fixed=m[3], broken=m[4], by=by); print(f"{k:26s} {m[0]:5.1f} {m[1]:8.1f} {m[0] - m[1]:8.1f} {m[2]:7.1f} {m[3]:6.1f} {m[4]:7.1f} |", " ".join(f"{v:5.1f}" for v in by.values()))
    (OUT / "compare.json").write_text(json.dumps(res, indent=1, default=float))
if __name__ == "__main__": main()
