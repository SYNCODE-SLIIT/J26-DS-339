"""S2: BPDR's rule on the key decision. python tools/bpdr_key.py read | copies PART OF | train FOLD SEED | all"""
import train_key as TK
from race_key import *
O = OUT / "ideas"
def finders():
    Ms = []
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    return Ms
def read():
    R = A.load(); Ms = finders() + [(R.finder, R.cut)]; torch.set_num_threads(4); res = {}
    for r in TK.prepare():
        z = np.load(RD.OUT / f"{r['k']}.npz"); h = dict(x=z["x"][:len(z["x"]) // 2 * 2], t=z["t"], f=z["f"], v=z["v"], e=z["e"]); L = [notes(M, h, c) for M, c in Ms] + [hum_notes(h["t"], h["f"], h["v"], h["e"])]; L = [n for n in L if len(n) >= 5]
        if len(L) >= 2: res[r["k"]] = L
    (O / "five_readings.pkl").write_bytes(pickle.dumps(res)); print("hums with readings", len(res))
def copies(part, of):
    torch.set_num_threads(2); Ms = finders(); cut = float(np.mean([c for _, c in Ms])); hu = {p.stem: p for i in (1, 2) for p in (W / f"datasets/humtrans_r{i}/audio").glob("*.wav")}; F_ = [(f"T{f.stem.split('_')[2]}", f) for f in sorted((D / "build").glob("*.wav"))] + [(k[:3], hu[k]) for k in RD.ready("dev") if k in hu]; tmp = O / f"tmp_c{part}.wav"; res = []
    for who_, f in F_[part::of]:
        x, sr = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = x[:int(19.9 * sr)]; rng = np.random.default_rng(len(res) + 1000 * part); L = []
        for k in range(7):
            n = int(rng.uniform(.010, .045) * sr) if k else 0; sf.write(tmp, x[n:], sr, subtype="FLOAT"); y, _, t, f0, v = S._load_voice(tmp, "sing"); X = H.features(y, sr, t, f0, v); X = X[:len(X) // 2 * 2].astype(np.float32)
            with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(X)[None]))[0].numpy() for M, _ in Ms], 0)
            L.append(H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), t, f0, v, frame_energy_db(y, sr, t)))
        if all(len(n) >= 5 for n in L): res.append(dict(who=who_, k=f.stem, L=L))
    tmp.unlink(missing_ok=True); (O / f"copies_{part}.pkl").write_bytes(pickle.dumps(res)); print("copies", part, len(res))
def start(f, seed): M = KJ.KeyJudge(); M.load_state_dict(torch.load(TK.OUT / f"judge_{f}{seed}.pt", weights_only=False)["state"]); return M
def train(f, seed, steps=300):
    full_speed(); torch.set_num_threads(3); FR = pickle.loads((O / "five_readings.pkl").read_bytes()); dev = RD.songs("dev"); w = RD.WHO[f]; L = [r for r in TK.prepare() if r["k"][:3] != w and int(r["k"].split("_")[1]) % 6 != f and r["k"].split("_")[1] not in dev and r["k"] in FR]
    for arm in ("rule", "no_rule"):
        torch.manual_seed(seed); rng = np.random.default_rng([seed, f, 8]); M = start(f, seed).train(); opt = torch.optim.AdamW(M.parameters(), 6e-4, weight_decay=.03); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=.1); t0 = time.time()
        for n in range(steps):
            Q = [L[rng.integers(len(L))] for _ in range(12)]; two = [rng.choice(len(FR[r["k"]]), 2, False) for r in Q]; a, b = (torch.log_softmax(M(*TK.pack([dict(r, notes=FR[r["k"]][q[j]]) for r, q in zip(Q, two)])), 1) for j in (0, 1)); y = torch.from_numpy(np.stack([TK.label(r) for r in Q]).astype(np.float32)); loss = -.5 * ((y * a).sum(1) + (y * b).sum(1)).mean()
            if arm == "rule": loss = loss + .5 * ((a.exp() - b.exp()) * (a - b)).sum(1).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
        torch.save(M.state_dict(), O / f"key_{arm}_{f}{seed}.pt"); print(arm, f, seed, round(loss.item(), 3), f"{(time.time() - t0) / steps:.2f} s a step", flush=True)
def report():
    torch.set_num_threads(5); C = [r for p in sorted(O.glob("copies_?.pkl")) for r in pickle.loads(p.read_bytes())]; lab = {r["k"]: TK.label(r) for r in TK.prepare()}; J = {}
    for f in range(6):
        for s in (0, 1):
            J["today", f, s] = start(f, s).eval()
            for a in ("rule", "no_rule"): M = KJ.KeyJudge(); M.load_state_dict(torch.load(O / f"key_{a}_{f}{s}.pt", weights_only=True)); J[a, f, s] = M.eval()
    ws = sorted({r["who"] for r in C}); Z = {}; ac = {}
    for r in C:
        X = TK.pack([dict(notes=n) for n in r["L"]]); fs = [RD.WHO.index(r["who"])] if r["who"] in RD.WHO else range(6)
        for a in ("today", "no_rule", "rule"):
            for f in fs:
                for s in (0, 1):
                    with torch.no_grad(): i = J[a, f, s](*X).argmax(1).numpy()
                    Z.setdefault((a, r["who"]), []).append(np.mean(i[1:] != i[0]))
                    if r["k"] in lab: ac.setdefault(a, []).append(np.mean(lab[r["k"]][i] > 0))
    m = {a: 100 * np.array([np.mean(Z[a, w]) for w in ws]) for a in ("today", "no_rule", "rule")}; ix = np.random.default_rng(0).integers(0, len(ws), (4000, len(ws))); print(len(C), "recordings", ws)
    for a in m: print(f"{a:8s} copies with another key {m[a].mean():.1f}% | untrained {m[a][[w[0] == 'T' for w in ws]].mean():.1f} hummers {m[a][[w[0] != 'T' for w in ws]].mean():.1f} | right key on hums {100 * np.mean(ac[a]):.1f}%")
    for c in ("no_rule", "today"): d = m[c] - m["rule"]; print(f"rule against {c}: {d.mean():.1f} points fewer", np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1), "| relative", round(100 * d.mean() / m[c].mean()), "%")
if __name__ == "__main__":
    a = sys.argv[1:]; {"read": read, "all": report}[a[0]]() if len(a) == 1 else (copies if a[0] == "copies" else train)(int(a[1]), int(a[2]))
