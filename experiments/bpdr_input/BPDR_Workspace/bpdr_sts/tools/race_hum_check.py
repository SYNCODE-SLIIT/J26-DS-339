"""Did the singing finder forget humming? HumTrans development songs (songs not in training). python tools/race_hum_check.py"""
from race_finder import *
torch.set_num_threads(4); R = A.load(); L = [TR.load(k) for k in RD.ready("dev")]; import reader_labels as LB
Ms = [("today", R.finder, R.cut)]
for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((p.stem, M.eval(), d["cut"]))
B = {}
for n, M, c in Ms: B[n] = np.array([TR.rate(r, notes(M, r, c))[:2] + [silent(notes(M, r, c), r["T"])] for r in L]) * 100
B["old rules"] = np.array([TR.rate(r, hum_notes(r["t"], r["f"], r["v"], r["e"]))[:2] + [silent(hum_notes(r["t"], r["f"], r["v"], r["e"]), r["T"])] for r in L]) * 100
for n, b in B.items(): print(f"{n:10s} right notes F1 {b[:, 0].mean():.1f} | starts F1 {b[:, 1].mean():.1f} | silent {b[:, 2].mean():.1f}")
new = np.mean([B[k] for k in B if k.startswith("finder")], 0); so = np.array([r["k"].split("_")[1] for r in L]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); N = np.array([(so == x).sum() for x in u])
for j, m in enumerate(("right notes", "starts")): d = (new - B["today"])[:, j]; print(len(L), "hums,", len(u), "songs: new minus today,", m, np.round(np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / N[ix].sum(1), [2.5, 97.5])], 1))
