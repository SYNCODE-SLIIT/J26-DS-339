"""Pilot 2, no training: the person LISTENS to our reading, taps when a note sounds wrong and slides it until it sounds right. python tools/pilot_ear.py PART(0-2) | all
plain        = each fix changes that note only (what any note editor does)
spread       = each fix also changes our belief about all other notes
spread+quiet = also: notes the person heard and did not stop at are probably right
Hum mistakes and listener are simulated. Everything has the same listener, the same number of rounds and the same starting tune."""
import json, sys
import numpy as np
from bpdr_sts.full_speed import full_speed; full_speed()
import pilot_listen as PL, teacher_small as TS
P, B, ASK = PL.P, 30, (0, 1, 3, 6, 10); EARS = dict(good=(.9, .9), middle=(.7, .75), poor=(.5, .5)); FALSE = .03; ASSUME = (.7, .75)      # (notices a wrong step, slides it exactly right); we always assume the middle one

class Tunes(PL.Tunes):
    def __init__(self, c, on, dur, rng, start):
        self.E = np.zeros((len(c) + 1, 2 * B + 1)); super().__init__(c, on, dur, rng, 1.0); self.start = start
    def sweep(self):
        q = np.arange(P); e = self.c - self.m; self.k = self.pick(PL.KEYS[:, self.m % 12].transpose(1, 0, 2).sum(2) * .8)
        for g, a in ((np.linspace(-.5, .5, 11), "t"), (np.linspace(-1, 1, 9), "d")):
            o = e - (self.d[:, None] * self.pos if a == "t" else self.t[:, None]); f = o[:, None] - (g[None, :, None] if a == "t" else g[None, :, None] * self.pos); setattr(self, a, g[self.pick(-(f ** 2).sum(2) / (2 * self.s[:, None] ** 2) - (np.abs(g) if a == "d" else 0))])
        o = e - self.t[:, None] - self.d[:, None] * self.pos; self.s = PL.SD[self.pick(-(o ** 2).sum(1)[:, None] / (2 * (PL.SD / 100) ** 2) - self.n * np.log(PL.SD / 100))] / 100
        z = self.c - self.t[:, None] - self.d[:, None] * self.pos; V = np.round(z).astype(int)[:, :, None] + np.arange(-3, 4); L = -(z[:, :, None] - V) ** 2 / (2 * self.s[:, None, None] ** 2) + .8 * PL.KEYS[self.k[:, None, None], V % 12]; F = [L[:, 0]]; S = []      # all notes of a tune are drawn together (forward, then backward)
        for i in range(1, self.n):
            st = V[:, i, None, :] - V[:, i - 1, :, None]; S.append(-.25 * np.abs(st) + self.E[i][np.clip(st, -B, B) + B]); x = F[-1][:, :, None] + S[-1]; h = x.max(1, keepdims=True); F.append(L[:, i] + h[:, 0] + np.log(np.exp(x - h).sum(1)))
        j = self.pick(F[-1]); self.m = self.m.copy(); self.m[:, -1] = V[q, -1, j]
        for i in range(self.n - 2, -1, -1): j = self.pick(F[i] + S[i][q, :, j]); self.m[:, i] = V[q, i, j]
    def note(self, i, steps, like, other): t = np.full(2 * B + 1, np.log(other)); t[np.clip(np.asarray(steps) + B, 0, 2 * B)] = np.log(like); self.E[i] += t

if __name__ == "__main__":
    if sys.argv[1] != "all":
        g = int(sys.argv[1]); O = []
        for k, N, y0, y in PL.cases()[g::3]:
            c, on, du = np.array([x["cents"] for x in N]), np.array([x["on"] for x in N]), np.array([x["off"] - x["on"] for x in N]); n = len(c); true = y0 + np.where(y != 99, y, 0); score = lambda m: float(TS.right(y, m - y0))
            for ear, (hit, exact) in EARS.items():
                for way in ("plain", "plain_rest", "spread", "spread+quiet"):
                    T = Tunes(c, on, du, np.random.default_rng([7, *k.encode()]), y0); [T.sweep() for _ in range(5)]; cur = T.best()[0]; L = np.random.default_rng([9, *k.encode()]); o = dict(k=k, ear=ear, way=way, n=n); o["0"] = score(cur); at = 1
                    for r in range(1, max(ASK) + 1):
                        tap = None
                        for j in [*range(at, n), *range(1, at)]:            # one listen, at most once through the tune
                            st, want = cur[j] - cur[j - 1], true[j] - true[j - 1]
                            if L.random() < (hit if st != want else FALSE): tap = j; break
                            if way == "spread+quiet": T.note(j, [st], 1 - FALSE, 1 - ASSUME[0])
                        if tap is not None:
                            j = tap; want = true[j] - true[j - 1]; got = want if L.random() < exact else want + L.choice([-2, -1, 1, 2], p=[.1, .4, .4, .1]); at = j + 1 if j + 1 < n else 1
                            if way == "plain": cur = cur.copy(); cur[j] = cur[j - 1] + got
                            elif way == "plain_rest": cur = cur.copy(); cur[j:] += got - (cur[j] - cur[j - 1])
                            else: T.note(j, [got - 1, got + 1], (1 - ASSUME[1]) * .4, .004); T.E[j][np.clip(got + B, 0, 2 * B)] += np.log(ASSUME[1]) - np.log(.004)
                        if way.startswith("spread"): [T.sweep() for _ in range(8)]; cur = T.best()[0]
                        if r in ASK: o[str(r)] = score(cur)
                    O.append(o)
        (PL.OUT / f"ear_{g}.json").write_text(json.dumps(O)); print(g, len(O))
    else:
        O = [o for g in range(3) for o in json.loads((PL.OUT / f"ear_{g}.json").read_text())]; rng = np.random.default_rng(0); res = {}
        for e in EARS:
            G = {w: {o["k"]: o for o in O if o["ear"] == e and o["way"] == w} for w in ("plain", "plain_rest", "spread", "spread+quiet")}; ks = sorted(G["plain"]); ix = rng.integers(0, len(ks), (4000, len(ks)))
            for w, D in G.items(): print(f"{e:7s}{w:13s}", [round(100 * float(np.mean([D[k][str(s)] for k in ks])), 1) for s in ASK]); res[f"{e} {w}"] = {s: round(100 * float(np.mean([D[k][str(s)] for k in ks])), 1) for s in ASK}
            for a, b in (("spread+quiet", "plain"), ("spread", "plain"), ("spread+quiet", "spread")):
                for s in ("3", "6", "10"): d = np.array([G[a][k][s] - G[b][k][s] for k in ks]); v = (100 * np.r_[d.mean(), np.percentile(d[ix].mean(1), [2.5, 97.5])]).round(1).tolist(); res[f"{e} {a} minus {b} {s}"] = v; print("   ", a, "-", b, s, v)
        res["hums"] = len(ks); res["notes_per_hum"] = float(np.mean([o["n"] for o in O])); print(res["hums"], res["notes_per_hum"]); (PL.OUT / "ear.json").write_text(json.dumps(res, indent=1))
