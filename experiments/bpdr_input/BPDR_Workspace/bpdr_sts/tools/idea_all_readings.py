"""Pilot, idea 2: chords that fit all likely readings (keys x beats) of a hum, against chords for the best reading. Real development hums, singer and song new.
Rule set before running: 'expected' must beat 'best guess' by 2 points in same-chord time, 95% interval over songs above zero. python tools/idea_all_readings.py FOLD | all"""
import json, pickle, sys
import numpy as np, torch
import reader_data as RD, train_beat as TB, train_key as TK
from bpdr_sts import beat_judge as B, key_judge as K, one_tune_data as D
from bpdr_sts.hum_tune import HumError, pick_chords, read_hum
from bpdr_sts.full_speed import full_speed; full_speed(); torch.set_num_threads(2); O = RD.R / "results/race/ideas"; O.mkdir(parents=True, exist_ok=True)
def look(ch, b): i = np.clip((b // 4).astype(int), 0, len(ch) - 1); return np.array([c[2] for c in ch])[i], np.array([c[3] == "m" for c in ch])[i]
KEEP = []
def run(f):
    KEEP.clear()
    RB = {r["k"]: r for r in pickle.loads((TB.OUT / "tunes.pkl").read_bytes())}; dev = RD.songs("dev"); T4 = D.load_tunes(); res = []; Js, Qs = [], []
    for q in "012":
        J = B.BeatJudge(); J.load_state_dict(torch.load(RD.R / f"results/reader/beat/judge_{f}{q}.pt", weights_only=False)["state"]); Js.append(J.eval()); Q = K.KeyJudge(); Q.load_state_dict(torch.load(TK.OUT / f"judge_{f}{q}.pt", weights_only=False)["state"]); Qs.append(Q.eval())
    for r in TK.prepare():
        k = r["k"]; s = k.split("_")[1]; b = RB.get(k)
        if b is None or k[:3] != RD.WHO[f] or not (int(s) % 6 == f or s in dev) or b["metre"] == 3: continue
        T, tb = r["T"], b["tb"]; t = T4["_".join(k.split("_")[1:3])]; up = int(np.round(r["move"])); key = ((r["key"][0] + up) % 12, "minor" if r["key"][1] else "major"); goal = pick_chords([dict(beat=a / 4., beats=(o - a) / 4., midi=int(m) + up) for a, o, m in zip(t["on"], t["off"], t["midi"])], *key); grid = np.arange(T[0, 0], T[-1, 1], .04); gr, gm = look(goal, np.interp(grid, T[:, 0], tb)); g = (gr + key[0]) % 12 + 12 * gm; new = r["notes"]
        i = np.clip(np.searchsorted(T[:, 0], grid, "right") - 1, 0, None); tune = np.where(grid < T[i, 1], (np.round(T[i, 2] + r["move"])).astype(int) % 12, -1)
        F, G, A = B.views(new); one = torch.ones(1, len(new)); on = np.array([n["on"] for n in new])
        with torch.no_grad(): pb = np.mean([torch.softmax(J(torch.from_numpy(F)[None], torch.from_numpy(G)[None], one), 1)[0].numpy() for J in Js], 0); pk = np.mean([torch.softmax(Q(torch.from_numpy(K.views(new))[None], one), 1)[0].numpy() for Q in Qs], 0)
        left = pb.copy(); Bs = []
        for _ in range(4):
            i, c, _ = B.together(left, A, on)
            if left[i] <= 0 and Bs: break
            Bs.append((tuple(A[i]), max(c, 1e-3))); x = (on[None] - A[:, 1:2]) * A[:, :1] / 60; d = np.abs((x - x[i] + 2) % 4 - 2); left[(d < .33).mean(1) >= .7] = 0; left[i] = 0
        C, P = [], []
        for kk in np.argsort(-pk)[:4]:
            for bh, c in Bs:
                try: q = read_hum(new, key_hint=K.KEYS[int(kk)], beat_hint=bh)
                except HumError: continue
                sec = 60 / q["tempo_bpm"]; first = new[0]["on"] - q["versions"]["close"][0]["beat"] * sec; cr, cm = look(pick_chords(q["versions"]["song"], q["key_pc"], q["mode"]), np.maximum(0, (grid - first) / sec)); C.append((cr + q["key_pc"]) % 12 + 12 * cm); P.append(pk[kk] * c)
        if not C: continue
        C = np.array(C); P = np.array(P) / np.sum(P); same = lambda c: float((c == g).mean()); V = np.zeros((24, len(grid))); [np.add.at(V, (c, np.arange(len(grid))), p) for c, p in zip(C, P)]; vote = V.argmax(0); ex = int(np.argmax([(P[:, None] * (C == c)).sum(0).mean() for c in C])); fit = lambda c: float(np.mean([(n - x % 12) % 12 in ((0, 3, 7) if x >= 12 else (0, 4, 7)) for n, x in zip(tune, c) if n >= 0]))
        W = {"best guess": C[int(P.argmax())], "expected, one reading": C[ex], "expected, moment by moment": vote, "CHEAT: best of all readings": C[int(np.argmax([same(c) for c in C]))]}; KEEP.append(dict(k=k, song=s, C=C, P=P, g=g, tune=tune)); res.append(dict(k=k, song=s, sure=float(P.max()), same={n: same(c) for n, c in W.items()}, fit={n: fit(c) for n, c in W.items()}, goal_fit=fit(g)))
    (O / f"readings_{f}.pkl").write_bytes(pickle.dumps(KEEP)); (O / f"readings_{f}.json").write_text(json.dumps(res)); print(f, len(res))
if __name__ == "__main__":
    if sys.argv[1] != "all": [run(int(a)) for a in sys.argv[1:]]
    else:
        R = [r for p in O.glob("readings_?.json") for r in json.loads(p.read_text())]; so = np.array([r["song"] for r in R]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); N = np.array([(so == x).sum() for x in u]); print(len(R), "hums; true chords fit the true tune", round(100 * np.mean([r["goal_fit"] for r in R]), 1))
        for m in ("same", "fit"):
            for n in R[0][m]: d = np.array([r[m][n] - r[m]["best guess"] for r in R]); print(m, n, round(100 * np.mean([r[m][n] for r in R]), 1), "gain", (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / N[ix].sum(1), [2.5, 97.5])]).round(1))
