"""Method A: today's finder trained further for singing with words. python tools/race_finder.py SEED STEPS ; then: check
Trains on HumTrans training songs + Vocadito training-role singers (2 people's labels). Checked on the 15 held-out Vocadito singers (seen before: development check). Saves to results/race only."""
import csv, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
from bpdr_sts.full_speed import full_speed; full_speed()
import torch, torch.nn.functional as F
import reader_data as RD, train_reader as TR
from bpdr_sts import hum_reader as H, reader_app as A
from bpdr_sts.decomposition import extract_f0_independent
from bpdr_sts.note_repair import frame_energy_db
from bpdr_sts.hum_tune import hum_notes
from race_band import pair
W = Path(__file__).resolve().parents[2]; V = W / "datasets/vocadito"; OUT = RD.R / "results/race"; HIGH = None
SING = [int("".join(c for c in str(t) if c.isdigit())) for t in json.loads((W / "results/studio/w3/declaration.json").read_text())["vocadito_train_excluded"]]
who = {int(r["track_id"]): r["singer_id"] for r in csv.DictReader(open(V / "vocadito_metadata.csv"))}; TRAIN_WHO = {who[t] for t in SING}; HELD = sorted(t for t in who if who[t] not in TRAIN_WHO)

def clip(n, phone=False):
    from scipy.signal import resample_poly
    x, sr = sf.read(V / f"Audio/vocadito_{n}.wav", dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
    if phone: x, sr = resample_poly(x, 80, sr // 100).astype(np.float32), 8000
    t, f, v = extract_f0_independent(x, sr)[:3]; X = H.features(x, sr, t, f, v); m = len(X) // 2 * 2; T = [np.loadtxt(V / f"Annotations/Notes/vocadito_{n}_notes{a}.csv", delimiter=",", ndmin=2) for a in ("A1", "A2")]; T = [np.c_[q[:, 0], q[:, 0] + q[:, 2], q[:, 1]] for q in T]
    return dict(n=n, x=X[:m], ys=[TR.target(q, m // 2) for q in T], T=T, t=t, f=f, v=v, e=frame_energy_db(x, sr, t))

def scores(on, T): h = pair(T[:, 0], on, .05); return 2 * h / max(1, len(on) + len(T)), pair(T[:, 0], on, .15) / len(T), pair(T[:, 0], on, .15) / max(1, len(on))
def silent(N, T): return float(np.mean([not any(q["on"] <= z < q["off"] for q in N) for a, b in T[:, :2] for z in np.arange(a, b, .05)]))
def notes(M, r, cut):
    with torch.no_grad(): p = torch.sigmoid(M(torch.from_numpy(r["x"].astype(np.float32))[None]))[0].numpy()
    return H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), r["t"], r["f"], r["v"], r["e"])

def tune_cut(M, L): return max(np.arange(.15, .65, .05), key=lambda c: np.mean([scores([q["on"] for q in notes(M, r, c)], T)[0] for r in L for T in r["T"]]))

if __name__ == "__main__":
    assert len(HELD) and not set(who[t] for t in HELD) & TRAIN_WHO; R = A.load()
    if sys.argv[1] != "check":
        seed, steps = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(3); torch.manual_seed(seed); rng = np.random.default_rng([seed, 77]); ks = RD.ready("train"); hum = [TR.load(k) for k in rng.choice(ks, 900, False)]; sing = [clip(n, ph) for n in SING for ph in (False, True)]; S = [dict(x=r["x"], y=y) for r in sing for y in r["ys"]]; M = H.HumReader(); M.load_state_dict(R.finder.state_dict()); M.train(); opt = torch.optim.AdamW(M.parameters(), 5e-4, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=.1); w = torch.tensor([4., 1.]); t0 = time.time(); hi = int(H.BANDS * .8)
        print("singers", len(TRAIN_WHO), "clips", len(SING), "held out singers", len({who[t] for t in HELD}), "clips", len(HELD), flush=True)
        for n in range(1, steps + 1):
            a, b = TR.batch(hum, rng, size=6), TR.batch(S, rng, size=10); X, Y, K = (torch.cat(q) for q in zip(a, b)); z = M(X); l = F.binary_cross_entropy_with_logits(z, Y, reduction="none") * (1 + (w - 1) * (Y > .3)); loss = (l.sum(-1) * K).sum() / K.sum(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
            if n % 200 == 0: print(n, round(loss.item(), 3), f"{(time.time() - t0) / n:.2f} s a step", flush=True)
        M.eval(); cut = float(tune_cut(M, sing)); torch.save(dict(state=M.state_dict(), cut=cut), OUT / f"finder_{seed}.pt"); print("saved, cut", round(cut, 2))
    else:
        L = {ph: [clip(n, ph) for n in HELD] for ph in (False, True)}; ms = {}
        for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); ms[p.stem] = (M.eval(), d["cut"])
        ways = {"today": lambda r: notes(R.finder, r, R.cut), "today, best cut": None, "old rules": lambda r: hum_notes(r["t"], r["f"], r["v"], r["e"]), **{k: (lambda r, q=q: notes(q[0], r, q[1])) for k, q in ms.items()}}; bc = tune_cut(R.finder, [clip(n) for n in SING]); ways["today, best cut"] = lambda r: notes(R.finder, r, bc); T0 = {}
        for ph in (False, True):
            print("telephone sound" if ph else "full sound"); B = {}
            for k, g in ways.items():
                Q = []
                for r in L[ph]: N = g(r); on = [q["on"] for q in N]; Q.append([*np.mean([scores(on, T) for T in r["T"]], 0), np.mean([silent(N, T) for T in r["T"]])])
                B[k] = np.array(Q); print(f"  {k:16s} F1 (50 ms) {100 * B[k][:, 0].mean():.1f} | starts found {100 * B[k][:, 1].mean():.1f} | right among found {100 * B[k][:, 2].mean():.1f} | silent {100 * B[k][:, 3].mean():.1f}")
            if ms:
                new = np.mean([B[k][:, 0] for k in ms], 0); s = np.array([who[n] for n in HELD]); u = np.unique(s); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
                for k in ("today", "old rules"): d = np.array([(new - B[k][:, 0])[s == q].mean() for q in u]); print("  new minus", k, np.round(100 * np.r_[d.mean(), np.percentile(d[ix].mean(1), [2.5, 97.5])], 1), "better for", int((d > 0).sum()), "of", len(u))
