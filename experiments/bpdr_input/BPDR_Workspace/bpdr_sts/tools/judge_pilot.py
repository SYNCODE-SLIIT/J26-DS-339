"""Whole-Tune Judge, pilot. python tools/judge_pilot.py make FOLD.. | all"""
import json, pickle, sys
import numpy as np, torch
import reader_data as RD, train_beat as TB, train_key as TK
from bpdr_sts import beat_judge as B, key_judge as K, one_tune_data as D
from bpdr_sts.hum_tune import HumError, pick_chords, read_hum, MAJOR, MINOR
from bpdr_sts.full_speed import full_speed; full_speed(); torch.set_num_threads(2); O = RD.R / "results/race/ideas"
NK, NB = 6, 6
def look(ch, b): i = np.clip((b // 4).astype(int), 0, len(ch) - 1); return np.array([c[2] for c in ch])[i], np.array([c[3] == "m" for c in ch])[i]
def sense(tunes):
    """what written tunes do: which step follows which, which step and which place in the bar notes start on, how tunes end"""
    st = np.ones((2, 13, 12)); pl = np.ones((2, 8, 12)); on_ = np.ones(8); end = np.ones((2, 12)); du = np.ones((2, 9))
    for t in tunes:
        k, m = D.tune_key(t["midi"], (t["off"] - t["on"]).astype(float)); m = int(m); d = (np.asarray(t["midi"]) - k) % 12; p = (np.asarray(t["on"]) // 2 % 8).astype(int); np.add.at(st[m], (np.r_[12, d[:-1]], d), 1); np.add.at(pl[m], (p, d), 1); np.add.at(on_, p, 1); end[m, d[-1]] += 1; np.add.at(du, ((p % 2 > 0).astype(int), np.clip((np.asarray(t["off"]) - np.asarray(t["on"])) // 2, 0, 8).astype(int)), 1)
    n = lambda x: np.log(x / x.sum(-1, keepdims=True)); return n(st), n(pl), n(on_), n(end), n(du)
def measures(N, q, G, lk, lb):
    st, pl, on_, end, du = G; s = q["versions"]["song"]; c = q["versions"]["close"]; m = int(q["mode"] == "minor"); mi = np.array([n["midi"] for n in s]); d = (mi - q["key_pc"]) % 12; b = np.array([n["beat"] for n in s]); L = np.array([n["beats"] for n in s]); p = np.round(b * 2).astype(int) % 8; w = np.minimum(L, 2); w = w / w.sum(); cb = np.array([n["beat"] for n in c]); ce = np.array([n["cents"] for n in N]) / 100 + 69; f = np.angle(np.exp(2j * np.pi * ce).mean()) / 2 / np.pi; ch = pick_chords(s, q["key_pc"], q["mode"]); r = np.array([x[2] for x in ch])[np.clip((b // 4).astype(int), 0, len(ch) - 1)]; mn = np.array([x[3] == "m" for x in ch])[np.clip((b // 4).astype(int), 0, len(ch) - 1)]; iv = (mi - q["key_pc"] - r) % 12; tone = np.where(mn, np.isin(iv, (0, 3, 7)), np.isin(iv, (0, 4, 7)))
    # does the tune repeat itself after 1, 2, 4 bars? only true for the right bar length
    e = np.arange(0, max(b[-1] + L[-1], 1), .5); i = np.clip(np.searchsorted(b, e + .01) - 1, 0, None); roll = mi[i]; dr = np.r_[1, np.diff(i)] > 0; rep = []
    for lag in (8, 16, 32): rep.append(float(np.mean((roll[lag:] == roll[:-lag]) & (dr[lag:] == dr[:-lag]))) - float(np.mean([np.mean((roll[lag + z:] == roll[:-lag - z]) & (dr[lag + z:] == dr[:-lag - z])) if len(e) > lag + z + 4 else 0 for z in (-3, -1, 1, 3)])) if len(e) > lag + 8 else 0.)
    return [lk, lb, float((w * st[m][np.r_[12, d[:-1]], d]).sum()), float((w * pl[m][p, d]).sum()), float(on_[p].mean()), float(end[m, d[-1]]), float(du[(p % 2 > 0).astype(int), np.clip(np.round(L * 2), 0, 8).astype(int)].mean()), float((w * tone).sum()), float((w * tone * (p % 4 == 0)).sum()), float((w * np.abs(ce - f - mi)).sum()), float(np.mean(np.abs(cb * 2 - np.round(cb * 2)))), float(np.mean(np.abs(cb * 4 - np.round(cb * 4)))), abs(np.log2(q["tempo_bpm"] / 100)), float(q["tempo_bpm"] > 140), float(q["tempo_bpm"] < 65), float(np.mean(p % 4 == 0)), float(p[0] == 0), float(L[-1]), m, *rep]
def run(f):
    RB = {r["k"]: r for r in pickle.loads((TB.OUT / "tunes.pkl").read_bytes())}; dev = RD.songs("dev"); T4 = D.load_tunes(); G = sense([t for k, t in T4.items() if k.split("_")[0] in set(RD.SPLIT["train"]) and int(k.split("_")[0]) % 6 != f]); res = []; Js, Qs = [], []
    for q in "012":
        J = B.BeatJudge(); J.load_state_dict(torch.load(RD.R / f"results/reader/beat/judge_{f}{q}.pt", weights_only=False)["state"]); Js.append(J.eval()); Q = K.KeyJudge(); Q.load_state_dict(torch.load(TK.OUT / f"judge_{f}{q}.pt", weights_only=False)["state"]); Qs.append(Q.eval())
    for r in TK.prepare():
        k = r["k"]; s = k.split("_")[1]; b = RB.get(k)
        if b is None or k[:3] != RD.WHO[f] or not (int(s) % 6 == f or s in dev) or b["metre"] == 3: continue
        T, tb = r["T"], b["tb"]; t = T4["_".join(k.split("_")[1:3])]; up = int(np.round(r["move"])); key = ((r["key"][0] + up) % 12, "minor" if r["key"][1] else "major"); goal = pick_chords([dict(beat=a / 4., beats=(o - a) / 4., midi=int(m) + up) for a, o, m in zip(t["on"], t["off"], t["midi"])], *key); grid = np.arange(T[0, 0], T[-1, 1], .04); gr, gm = look(goal, np.interp(grid, T[:, 0], tb)); g = (gr + key[0]) % 12 + 12 * gm; new = r["notes"]
        F, Gg, A = B.views(new); one = torch.ones(1, len(new)); on = np.array([n["on"] for n in new])
        with torch.no_grad(): pb = np.mean([torch.softmax(J(torch.from_numpy(F)[None], torch.from_numpy(Gg)[None], one), 1)[0].numpy() for J in Js], 0); pk = np.mean([torch.softmax(Q(torch.from_numpy(K.views(new))[None], one), 1)[0].numpy() for Q in Qs], 0)
        left = pb.copy(); Bs = []
        for _ in range(NB):
            i, c, _ = B.together(left, A, on)
            if left[i] <= 0 and Bs: break
            Bs.append((tuple(A[i]), max(c, 1e-4))); x = (on[None] - A[:, 1:2]) * A[:, :1] / 60; d = np.abs((x - x[i] + 2) % 4 - 2); left[(d < .33).mean(1) >= .7] = 0; left[i] = 0
        C, P, X = [], [], []
        for kk in np.argsort(-pk)[:NK]:
            for bh, c in Bs:
                try: q = read_hum(new, key_hint=K.KEYS[int(kk)], beat_hint=bh)
                except HumError: continue
                sec = 60 / q["tempo_bpm"]; first = new[0]["on"] - q["versions"]["close"][0]["beat"] * sec; cr, cm = look(pick_chords(q["versions"]["song"], q["key_pc"], q["mode"]), np.maximum(0, (grid - first) / sec)); C.append((cr + q["key_pc"]) % 12 + 12 * cm); P.append(pk[kk] * c); X.append(measures(new, q, G, float(np.log(pk[kk] + 1e-4)), float(np.log(c))))
        if len(C) < 2: continue
        C = np.array(C); res.append(dict(k=k, song=s, who=k[:3], C=C, P=np.array(P), X=np.array(X), y=(C == g).mean(1)))
    (O / f"judge_{f}.pkl").write_bytes(pickle.dumps(res)); print(f, len(res), flush=True)
def report():
    from sklearn.ensemble import HistGradientBoostingRegressor as GB, ExtraTreesRegressor as ET
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    R = [r for p in sorted(O.glob("judge_?.pkl")) for r in pickle.loads(p.read_bytes())]; so = np.array([r["song"] for r in R]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); N = np.array([(so == x).sum() for x in u]); ci = lambda d: (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / N[ix].sum(1), [2.5, 97.5])]).round(1).tolist()
    rel = lambda r, c: (lambda Z: np.c_[Z, Z - Z.max(0), Z - Z.mean(0)])(r["X"][:, c]); al = list(range(R[0]["X"].shape[1])); base = np.array([r["y"][r["P"].argmax()] for r in R]); W = {"best guess": base}
    W["expected"] = np.array([r["y"][int(np.argmax([(r["P"][:, None] * (r["C"] == c)).sum(0).mean() for c in r["C"]]))] for r in R]); W["CHEAT best reading"] = np.array([r["y"].max() for r in R])
    for n, c, mk in (("judge, chances only", [0, 1], lambda: ET(300, min_samples_leaf=8, n_jobs=4, random_state=0)), ("judge, simple line", al, lambda: make_pipeline(StandardScaler(), Ridge(30.))), ("JUDGE, whole tune", al, lambda: ET(300, min_samples_leaf=8, max_features=.4, n_jobs=4, random_state=0))):
        out = np.zeros(len(R))
        for w in sorted({r["who"] for r in R}):
            te = [i for i, r in enumerate(R) if r["who"] == w]
            for part in np.array_split(np.unique(so[te]), 4):
                q = [i for i in te if so[i] in part]; tr = [r for r in R if r["who"] != w and r["song"] not in part]; M = mk().fit(np.vstack([rel(r, c) for r in tr]), np.concatenate([r["y"] - r["y"].mean() for r in tr]))
                for i in q: out[i] = R[i]["y"][M.predict(rel(R[i], c)).argmax()]
        W[n] = out
    print(len(R), "hums,", len(u), "songs,", round(np.mean([len(r["y"]) for r in R]), 1), "readings each")
    for n, v in W.items(): print(f"{n:22s} {100 * v.mean():.1f} | gain over best guess {ci(v - base)} | over expected {ci(v - W['expected'])} | people", [round(100 * float(np.mean((v - base)[[r['who'] == w for r in R]])), 1) for w in sorted({r['who'] for r in R})])
if __name__ == "__main__": report() if sys.argv[1] == "all" else [run(int(a)) for a in sys.argv[2:]]
