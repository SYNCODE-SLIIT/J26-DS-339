"""Train and test the Beat Judge. python tools/train_beat.py FOLD(0-5) SEED STEPS
Fold i: singer i and every sixth song are left out together, so the tested singer and the tested songs are both new. Notes come from the Hum Reader that never heard that singer."""
import json, pickle, sys, time
import numpy as np, torch
import reader_data as RD, reader_labels as L
from reader_notes import make
from bpdr_sts import beat_judge as B, hum_reader as H, hum_tune as HT
from bpdr_sts.full_speed import full_speed
OUT = RD.R / "results/reader/beat"

def prepare():
    p = OUT / "tunes.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    from bpdr_sts import one_tune_data as D
    N, T4, out = make(), D.load_tunes(), []
    for k in N:
        z = np.load(RD.OUT / f"{k}.npz"); T = z["T"]; t = T4.get("_".join(k.split("_")[1:3])); n = H.with_pitch(N[k]["bounds"], z["t"], z["f"], z["v"], z["e"])
        if t is None or len(t["on"]) != len(T) or len(n) < 6 or not (np.diff(T[:, 0]) > 0).all(): continue
        F, G, A = B.views(n); tb = t["on"] / 4.; q = np.array([B.agree(T[:, 0], tb, *a) for a in A]); on, dur = np.array([x["on"] for x in n]), np.array([x["off"] - x["on"] for x in n]); g = HT._beat.guess_beat([dict(onset_s=a, duration_s=b) for a, b in zip(on, dur)])
        out.append(dict(k=k, F=F.astype(np.float16), G=G, A=A, q=q, rule=B.agree(T[:, 0], tb, g["tempo_bpm"], g["first_beat_s"]) if g else 0., metre=t["metre"][0], start=int(t["on"][0] % 16), notes=n, T=T, tb=tb))
    OUT.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(out)); return out

def written(T, rng):
    """a written tune as a person might hum it: uneven timing, slow change of speed, a few notes missed or split by the note finder"""
    b = 60 / np.exp(rng.normal(np.log(92), .25)); tb = T["on"] / 4.; x = tb - tb[0]; n = len(tb); on = b * x * (1 + rng.normal(0, .015) * x / max(x[-1], 1)) + np.cumsum(rng.normal(0, .006, n)) + rng.normal(0, .025, n) + rng.uniform(.1, 2); on = np.maximum.accumulate(on) + np.arange(n) * 1e-4; off = np.minimum(np.maximum(on + .06, on + b * (T["off"] - T["on"]) / 4 * rng.uniform(.6, 1, n)), np.r_[on[1:], 1e9]); c = 100. * (T["midi"] - 69) + rng.uniform(-600, 600) + rng.normal(0, rng.uniform(15, 70), n); db = rng.normal(0, 3, n) + (tb % 1 == 0)
    N = [dict(on=float(a), off=float(max(o, a + .05)), cents=float(m), db=float(l)) for a, o, m, l in zip(on, off, c, db) if rng.random() > .03]
    if rng.random() < .3 and len(N) > 8: i = int(rng.integers(1, len(N))); d = N[i]; h = (d["on"] + d["off"]) / 2; N[i:i + 1] = [dict(d, off=h), dict(d, on=h)]
    if len(N) < 6: return None
    F, G, A = B.views(N); q = np.array([B.agree(on, tb, *a) for a in A]); return dict(F=F, G=G, q=q) if q.max() >= .7 else None

def tunes_for(f):
    """written tunes without the tested songs or copies of them: HumTrans training songs, and POP909 + Nottingham"""
    from bpdr_sts import one_tune_data as OD
    p = RD.R / f"results/reader/written_{f}.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    TT = OD.load_tunes(); mine = {k: t for k, t in TT.items() if k.split("_")[0] in set(RD.SPLIT["train"]) and int(k.split("_")[0]) % 6 != f}; q = RD.R / "results/reader/more.pkl"
    if not q.is_file(): q.write_bytes(pickle.dumps(OD.load_more()))
    more, _ = OD.without_copies(pickle.loads(q.read_bytes()), {k: t for k, t in TT.items() if k not in mine}); r = (list(mine.values()), list(more.values())); p.write_bytes(pickle.dumps(r)); return r

def pack(L_):
    n = max(r["F"].shape[1] for r in L_); X = np.zeros((len(L_), B.TOP * 4, n, B.NOTE_IN), np.float32); K = np.zeros((len(L_), n), np.float32)
    for i, r in enumerate(L_): X[i, :, :r["F"].shape[1]] = r["F"]; K[i, :r["F"].shape[1]] = 1
    return torch.from_numpy(X), torch.from_numpy(np.stack([r["G"] for r in L_])), torch.from_numpy(K)

def chances(M, L_):
    M.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(L_), 6): out += list(torch.softmax(M(*pack(L_[i:i + 6])), 1).numpy())
    M.train(); return out

if __name__ == "__main__":
    full_speed(); f, seed, steps = map(int, sys.argv[1:4]); tag = sys.argv[4] if len(sys.argv) > 4 else "beat_v2"; equal = tag == "beat_v3"; w = RD.WHO[f] if f < 6 else "all";      # 6 = the model for the app: nobody left out, only the dev songs
    small = OUT / f"small_{f}.pkl"
    if steps == 0:                                                     # only make the small data file, so that training needs little memory
        dev = RD.songs("dev"); grp = lambda r: int(r["k"].split("_")[1]) % 6 == f; keep = lambda r: dict(k=r["k"], F=r["F"], G=r["G"], q=r["q"], rule=r["rule"], start=r["start"]); D = [r for r in prepare() if r["metre"] != 3 and L.steady(r["k"])]
        A = [keep(r) for r in D if r["k"][:3] != w and not grp(r) and r["k"].split("_")[1] not in dev and r["q"].max() >= .7]; V = [keep(r) for r in D if r["k"][:3] == w and (grp(r) or r["k"].split("_")[1] in dev) or f == 6 and r["k"].split("_")[1] in dev]; W1, W2 = ([{a: t[a] for a in ("on", "off", "midi")} for t in u if t["metre"][0] in (2, 4)] for u in tunes_for(f)); small.write_bytes(pickle.dumps((A, V, W1, W2))); print(f, len(A), len(V), len(W1), len(W2)); sys.exit()
    torch.set_num_threads(6); torch.manual_seed(seed); rng = np.random.default_rng([seed, f]); A, V, W1, W2 = pickle.loads(small.read_bytes()); print("train", len(A), "test", len(V), "written", len(W1), len(W2), flush=True)
    M = B.BeatJudge(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.03); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps, pct_start=.1); t0 = time.time(); a = 0.; CK = OUT / f"half_{tag}_{f}{seed}.pt"; one = [r for r in A if r["start"] == 0]; two = [r for r in A if r["start"] != 0]; print("start on beat 1:", len(one), "not:", len(two), flush=True); begin = 0
    if CK.is_file(): c = torch.load(CK, weights_only=False); M.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); sch.load_state_dict(c["s"]); begin = c["n"]; rng = np.random.default_rng([seed, f, begin]); print("goes on from step", begin, flush=True)
    for n in range(begin + 1, steps + 1):
        Q = [u[rng.integers(len(u))] for u in [one, two] * 4] if equal else [A[i] for i in rng.integers(0, len(A), 16 if tag == "beat" else 8)]      # "beat" = version 1, real hums only
        while len(Q) < 16:
            u = W1 if rng.random() < .4 else W2; t = u[rng.integers(len(u))]
            if equal and (t["on"][0] % 16 == 0) != (len(Q) % 2 == 0): continue      # half start on beat 1, half do not
            z = written(t, rng); Q += [z] if z else []
        opt.zero_grad()
        for h in range(0, 16, 4):                                      # four small pieces give the same step with a quarter of the memory
            U = Q[h:h + 4]; X, G, K = pack(U); q = np.stack([r["q"] for r in U]); y = np.where(q >= np.maximum(.7, q.max(1, keepdims=True) - .05), 1., 0.); y = torch.from_numpy((y / y.sum(1, keepdims=True)).astype(np.float32)); loss = -(y * torch.log_softmax(M(X, G, K), 1)).sum(1).sum() / 16; loss.backward(); a += loss.item()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
        if n % 200 == 0: print(n, round(a / 200, 3), f"{(time.time() - t0) / (n - begin):.2f} s a step", flush=True); a = 0.; torch.save(dict(m=M.state_dict(), o=opt.state_dict(), s=sch.state_dict(), n=n), CK.with_suffix(".tmp")); CK.with_suffix(".tmp").replace(CK)
    P = chances(M, V); CK.unlink(missing_ok=True); NEW = OUT.parent / tag; NEW.mkdir(exist_ok=True); torch.save(dict(state=M.state_dict(), fold=f, seed=seed), NEW / f"judge_{f}{seed}.pt"); R = [dict(k=r["k"], p=float(p.max()), best=int(p.argmax()), chance=p, right=float(r["q"][p.argmax()]), rule=r["rule"], start=r["start"]) for r, p in zip(V, P)]; (NEW / f"test_{f}{seed}.pkl").write_bytes(pickle.dumps(R)); print(json.dumps(dict(fold=w, tested=len(R), rules=round(100 * float(np.mean([r["rule"] >= .7 for r in R])), 1), model=round(100 * float(np.mean([r["right"] >= .7 for r in R])), 1), mean_sure=round(float(np.mean([r["p"] for r in R])), 2))))
