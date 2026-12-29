from race_compare import *
torch.set_num_threads(4); R = A.load(); Hd = heard(); P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; Ms = []
for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
def key_of(N): g = R.judge(N)["keys"][0]; return (g["key_pc"] + (3 if g["mode"] == "minor" else 0)) % 12
rows = []
for r in P:
    h = Hd[r["q"]]; t = np.array(r["t"]); ok = np.isfinite(np.array(r["sung"], float)); t = t[ok]; T = np.array(r["true"], float)[ok]; N0 = notes(R.finder, h, R.cut)
    if len(N0) < 5: continue
    y0 = hold(t, *in_app(N0, R)); a = right(y0, T)
    for M, c in Ms:
        N = notes(M, h, c); y = hold(t, *in_app(N, R)); u = right(y, T); b = a & ~u; same = key_of(N) == key_of(N0); y1 = y.copy()
        rows.append((same, b.sum() / max(1, a.sum()), (b & np.isnan(y)).sum() / max(1, b.sum()), a.mean(), u.mean()))
Z = np.array(rows, float)
for n, k in (("same key as before", Z[:, 0] == 1), ("other key chosen", Z[:, 0] == 0)): print(n, int(k.sum()), "of", len(Z), "| broken", round(100 * Z[k, 1].mean(), 1), "| right before", round(100 * Z[k, 3].mean(), 1), "after", round(100 * Z[k, 4].mean(), 1))
print("readings with under 2% broken", round(100 * (Z[:, 1] < .02).mean()), "% | half of all damage sits in", int((np.cumsum(np.sort(Z[:, 1])[::-1]) < Z[:, 1].sum() / 2).sum()) + 1, "of", len(Z))
