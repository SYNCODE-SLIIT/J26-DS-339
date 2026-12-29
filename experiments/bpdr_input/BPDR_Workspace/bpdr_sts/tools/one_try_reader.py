"""Trained reading of the meant notes after ONE try, against today's reading (rule in PLAN.md). python tools/one_try_reader.py prepare | FOLD | all | app"""
import json, pickle, sys
import numpy as np, torch
from torch import nn
import teacher_small as TS, reader_data as RD, train_key as TK
from pilot_takes_parts import bad
OUT = RD.R / "results/reader/one_try"

def samples():
    p = OUT / "samples.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    S = {"real": [], "bad": [], "more": []}
    for r in TK.prepare(): S["real"].append(TS.prepare(r, r["notes"], None)); S["bad"].append(TS.prepare(r, TK.bad(r)["notes"], None)); S["more"].append(TS.prepare(r, bad(r, 7), None))
    S = {k: [dict(x=q["mean"], y=q["y"], k=q["k"]) for q in v if q] for k, v in S.items()}; OUT.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(S)); return S

def train(tr, seed, steps=1200):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); M = TS.Net(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps, pct_start=.1)
    for _ in range(steps):
        Q = [tr[n][rng.integers(len(tr[n]))] for n in ["real"] * 10 + ["more"] * 6]; n = max(len(q["y"]) for q in Q); X = np.zeros((16, n, 7, 15), np.float32); Y = np.full((16, n), -1)
        for i, q in enumerate(Q): X[i, :len(q["y"])] = q["x"]; Y[i, :len(q["y"])] = np.where(np.abs(q["y"]) <= 3, q["y"] + 3, -1)
        loss = nn.functional.cross_entropy(M(torch.from_numpy(X)).flatten(0, 1), torch.from_numpy(Y).flatten(), ignore_index=-1); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return M.eval()

if __name__ == "__main__":
    torch.set_num_threads(3); a = sys.argv[1]
    if a == "prepare": print({k: len(v) for k, v in samples().items()})
    elif a == "app":                                                   # the model for the app: everybody, only the dev songs left out
        S = samples(); dev = RD.songs("dev"); P = [train({n: [q for q in v if q["k"].split("_")[1] not in dev] for n, v in S.items()}, s) for s in range(3)]; p = RD.R / "models/hum_reader/notes.pt"; torch.save(dict(nets=[m.state_dict() for m in P]), p); print(p)
    elif a != "all":
        f = int(a); S = samples(); dev = RD.songs("dev"); w = RD.WHO[f]; held = lambda q: int(q["k"].split("_")[1]) % 6 == f or q["k"].split("_")[1] in dev; tr = {n: [q for q in v if q["k"][:3] != w and not held(q)] for n, v in S.items()}; P = [train(tr, s) for s in range(3)]; out = []
        with torch.no_grad():
            for kind in ("real", "bad"):
                for q in S[kind]:
                    if q["k"][:3] == w and held(q): z = np.mean([torch.softmax(M(torch.from_numpy(q["x"])[None])[0], 1).numpy() for M in P], 0); out.append(dict(k=q["k"], kind=kind, y=q["y"], pick=z.argmax(1) - 3, sure=z.max(1)))
        (OUT / f"fold_{f}.pkl").write_bytes(pickle.dumps(out)); print(w, len(out), flush=True)
    else:
        O = [o for f in range(6) for o in pickle.loads((OUT / f"fold_{f}.pkl").read_bytes())]; rng = np.random.default_rng(0); res = {}; import collections
        for kind in ("real", "bad"):
            Q = [o for o in O if o["kind"] == kind]; so = np.array([o["k"].split("_")[1] for o in Q]); u = np.unique(so); i = rng.integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); new = np.array([TS.right(o["y"], o["pick"]) for o in Q]); old = np.array([TS.right(o["y"], 0 * o["y"]) for o in Q]); d = new - old; G, H, sh, sr = [], [], [], []
            for o in Q: m = o["y"] != 99; e0 = o["y"][m] == 0; e1 = o["pick"][m] == o["y"][m]; G.append((e0 & ~e1).sum() / max(1, e0.sum())); H.append(((~e0) & e1).sum() / max(1, (~e0).sum())); sh += list(o["sure"][m] >= .9); sr += list(e1)
            sh, sr = np.array(sh), np.array(sr); res[kind] = dict(tries=len(Q), songs=len(u), today=round(100 * float(old.mean()), 1), trained=round(100 * float(new.mean()), 1), gain=(100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[i].sum(1) / C[i].sum(1), [2.5, 97.5])]).round(1).tolist(), right_made_wrong=round(100 * float(np.mean(G)), 2), by_person={w: [round(100 * float(old[[o["k"][:3] == w for o in Q]].mean()), 1), round(100 * float(new[[o["k"][:3] == w for o in Q]].mean()), 1)] for w in RD.WHO}, sure_90=[round(100 * float(sh.mean()), 1), round(100 * float(sr[sh].mean()), 1)]); print(kind, res[kind])
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
