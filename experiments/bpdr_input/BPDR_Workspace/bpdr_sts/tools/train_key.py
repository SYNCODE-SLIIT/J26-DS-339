"""Train and test the Key Judge. python tools/train_key.py FOLD(0-5) SEED STEPS
Same parts as the Beat Judge: the tested singer and the tested songs are both new. The true key is worked out from the written tune (tune_key), so it is an estimate too.
Training mixes real hums, real hums with extra computer-made mistakes, and written tunes (HumTrans training songs, POP909, Nottingham) with such mistakes.
Tested on real hums, and on the same hums with extra mistakes of 'bad' strength from another program (note_repair_eval settings)."""
import json, pickle, sys, time
import numpy as np, torch
import reader_data as RD, reader_labels as L
from bpdr_sts import key_judge as K, one_tune_data as D
from bpdr_sts.full_speed import full_speed
from bpdr_sts.hum_tune import HumError, read_hum
OUT = RD.R / "results/reader/key"

def prepare():
    p = OUT / "tunes.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    out = []
    for r in pickle.loads((RD.R / "results/reader/beat/tunes.pkl").read_bytes()):
        T, n = r["T"], r["notes"]; r.pop("F")
        if not L.steady(r["k"]): continue
        on = np.array([x["on"] for x in n]); c = 69 + np.array([x["cents"] for x in n]) / 100; j = np.abs(T[:, 0][:, None] - on[None]).argmin(1); d = c[j] - T[:, 2]; ok = np.abs(T[:, 0] - on[j]) < .1
        if ok.sum() < 6: continue
        w = np.round(np.median(d[ok]) * 4) / 4; k, m = D.tune_key(T[:, 2].astype(int), T[:, 1] - T[:, 0]); t = D.tune_key(T[:, 2].astype(int), np.diff(np.r_[r["tb"], r["tb"][-1] + 1]).astype(float)); out.append(dict(k=r["k"], notes=n, move=float(np.median(d[ok])), key=(int(t[0]), int(t[1])), T=T))
    OUT.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(out)); return out

def label(r):
    """the true key as the person hummed it; between two keys both count half"""
    y = np.zeros(24); m = r["move"]; lo = int(np.floor(m)); up = m - lo; up = 0. if up < .3 else 1. if up > .7 else .5
    y[(r["key"][0] + lo) % 12 + 12 * r["key"][1]] += 1 - up; y[(r["key"][0] + lo + 1) % 12 + 12 * r["key"][1]] += up; return y

def worse(n, rng, q):
    """more pitch mistakes: each note off by its own amount, a slow drift, and some notes a whole step wrong"""
    c = np.array([x["cents"] for x in n]); g = len(c); d = rng.normal(0, 85 * q, g) + np.linspace(-.5, .5, g) * rng.normal(0, 130 * q) + (rng.random(g) < .12 * q) * rng.choice([-200, -100, 100, 200], g); return [dict(x, cents=float(a)) for x, a in zip(n, c + d)]

def bad(r):
    import note_repair_eval as E
    sd, dr, _, _, _, _ = E.SCEN["bad"]; rng = np.random.default_rng([339, *r["k"].encode()]); n = r["notes"]; u = np.array([x["on"] for x in n]) / n[-1]["off"]; d = rng.normal(0, sd, len(n)) + rng.choice([-1, 1]) * dr * (u - .5); return dict(r, notes=[dict(x, cents=x["cents"] + float(a)) for x, a in zip(n, d)])

def written(T, rng):
    """a written tune as if somebody hummed it"""
    b = 60 / rng.uniform(60, 150); on = T["on"] / 4 * b + rng.normal(0, .02, len(T["on"])); off = np.maximum(on + .07, T["off"] / 4 * b * 1. - rng.uniform(0, .12, len(on))); s = rng.uniform(-600, 600); n = [dict(on=float(a), off=float(o), cents=float(100 * (m - 69) + s + e), db=float(l)) for a, o, m, e, l in zip(on, off, T["midi"], rng.normal(0, 28, len(on)), rng.normal(0, 3, len(on)))]
    k, m = D.tune_key(T["midi"], (T["off"] - T["on"]).astype(float)); return dict(notes=worse(n, rng, rng.uniform(0, 1.1)), key=(int(k), int(m)), move=s / 100)

def pack(Q):
    X = [K.views(r["notes"]) for r in Q]; n = max(x.shape[1] for x in X); A, H = np.zeros((len(Q), 24, n, K.NOTE_IN), np.float32), np.zeros((len(Q), n), np.float32)
    for i, x in enumerate(X): A[i, :, :x.shape[1]] = x; H[i, :x.shape[1]] = 1
    return torch.from_numpy(A), torch.from_numpy(H)

def chances(M, Q):
    M.eval()
    with torch.no_grad(): z = np.concatenate([torch.softmax(M(*pack(Q[i:i + 32])), 1).numpy() for i in range(0, len(Q), 32)])
    M.train(); return z

if __name__ == "__main__":
    full_speed(); torch.set_num_threads(4); f, seed, steps = map(int, sys.argv[1:4]); torch.manual_seed(seed); rng = np.random.default_rng([seed, f, 5]); R = prepare(); w = RD.WHO[f] if f < 6 else "all";             # 6 = the model for the app: nobody left out, only the dev songs
    dev = RD.songs("dev"); grp = lambda s: int(s) % 6 == f; so = lambda r: r["k"].split("_")[1]
    A = [r for r in R if r["k"][:3] != w and not grp(so(r)) and so(r) not in dev]; V = [r for r in R if r["k"][:3] == w and (grp(so(r)) or so(r) in dev) or f == 6 and so(r) in dev]; T = D.load_tunes(); S = RD.SPLIT; mine = {k: t for k, t in T.items() if k.split("_")[0] in set(S["train"]) and not grp(k.split("_")[0])}; held = {k: t for k, t in T.items() if k not in mine}; more, _ = D.without_copies(D.load_more(), held); W = list(mine.values()) * 4 + list(more.values()); print("real hums", len(A), "written", len(W), "test", len(V), flush=True)
    M = K.KeyJudge(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.03); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps, pct_start=.1); t0 = time.time(); a = 0.
    for n in range(1, steps + 1):
        Q = []
        for _ in range(16): r = A[rng.integers(len(A))]; Q.append(r if rng.random() < .5 else dict(r, notes=worse(r["notes"], rng, rng.uniform(0, 1.1))))
        Q += [written(W[rng.integers(len(W))], rng) for _ in range(16)]; y = torch.from_numpy(np.stack([label(r) for r in Q]).astype(np.float32)); loss = -(y * torch.log_softmax(M(*pack(Q)), 1)).sum(1).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); a += loss.item()
        if n % 200 == 0: print(n, round(a / 200, 3), f"{(time.time() - t0) / n:.2f} s a step", flush=True); a = 0.
    torch.save(dict(state=M.state_dict(), fold=f, seed=seed), OUT / f"judge_{f}{seed}.pt"); O = []
    for kind, Q in (("real", V), ("bad", [bad(r) for r in V])):
        for r, p in zip(Q, chances(M, Q)):
            y = label(r); o = dict(k=r["k"], kind=kind, chance=p, y=y); 
            try: z = read_hum(r["notes"]); o.update(rule=z["key_pc"] + 12 * (z["mode"] == "minor"), rule_p=float(z["key_probability"]))
            except HumError: continue
            c = 69 + np.array([x["cents"] for x in r["notes"]]) / 100; g = D.tune_key(np.round(c).astype(int), np.array([x["off"] - x["on"] for x in r["notes"]])); o["simple"] = int(g[0] + 12 * g[1]); O.append(o)
    (OUT / f"test_{f}{seed}.pkl").write_bytes(pickle.dumps(O))
    for kind in ("real", "bad"): q = [o for o in O if o["kind"] == kind]; print(json.dumps(dict(fold=w, kind=kind, n=len(q), rules=round(100 * float(np.mean([o["y"][o["rule"]] > 0 for o in q])), 1), simple=round(100 * float(np.mean([o["y"][o["simple"]] > 0 for o in q])), 1), model=round(100 * float(np.mean([o["y"][o["chance"].argmax()] > 0 for o in q])), 1), says=round(float(np.mean([o["chance"].max() for o in q])), 2))))
