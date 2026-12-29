"""The deciding pilot: SAME listener (judges each note against the whole tune), same rounds, same start. editor = only the fixed note changes. spread = the fix also updates all other notes. quiet = notes let pass count too.
python tools/pilot_ear_same.py PART(0-2) | all. Mistakes and listener are simulated."""
import json, sys
import numpy as np
from bpdr_sts.full_speed import full_speed; full_speed()
import pilot_listen as PL, pilot_ear as PE, teacher_small as TS
R, U = 14, np.arange(-6, 7); WAYS = ("editor", "spread", "quiet"); HIT, EXACT = PE.ASSUME

class Tunes(PE.Tunes):
    """answers are about notes in the frame of the tune we play; u = how far a possible tune sits from that frame"""
    def __init__(self, c, on, dur, rng, start): self.G = np.zeros((len(c), 2 * R + 1)); self.f = np.asarray(start); self.u = np.zeros(PL.P, int); super().__init__(c, on, dur, rng, start)
    def look(self, x): return np.clip(x, -R, R) + R
    def sweep(self):
        q = np.arange(PL.P); e = self.c - self.m; self.k = self.pick(PL.KEYS[:, self.m % 12].transpose(1, 0, 2).sum(2) * .8)
        for g, a in ((np.linspace(-.5, .5, 11), "t"), (np.linspace(-1, 1, 9), "d")):
            o = e - (self.d[:, None] * self.pos if a == "t" else self.t[:, None]); f = o[:, None] - (g[None, :, None] if a == "t" else g[None, :, None] * self.pos); setattr(self, a, g[self.pick(-(f ** 2).sum(2) / (2 * self.s[:, None] ** 2) - (np.abs(g) if a == "d" else 0))])
        o = e - self.t[:, None] - self.d[:, None] * self.pos; self.s = PL.SD[self.pick(-(o ** 2).sum(1)[:, None] / (2 * (PL.SD / 100) ** 2) - self.n * np.log(PL.SD / 100))] / 100; I = np.arange(self.n)
        self.u = U[self.pick(self.G[I, self.look(self.m[:, None] - self.f - U[None, :, None])].sum(2) + ((self.m - self.f)[:, None] == U[None, :, None]).sum(2))]
        z = self.c - self.t[:, None] - self.d[:, None] * self.pos; V = np.round(z).astype(int)[:, :, None] + np.arange(-3, 4); L = -(z[:, :, None] - V) ** 2 / (2 * self.s[:, None, None] ** 2) + .8 * PL.KEYS[self.k[:, None, None], V % 12] + self.G[I[None, :, None], self.look(V - self.f[None, :, None] - self.u[:, None, None])]; F = [L[:, 0]]; S = []
        for i in range(1, self.n): S.append(-.25 * np.abs(V[:, i, None, :] - V[:, i - 1, :, None])); x = F[-1][:, :, None] + S[-1]; h = x.max(1, keepdims=True); F.append(L[:, i] + h[:, 0] + np.log(np.exp(x - h).sum(1)))
        j = self.pick(F[-1]); self.m = self.m.copy(); self.m[:, -1] = V[q, -1, j]
        for i in range(self.n - 2, -1, -1): j = self.pick(F[i] + S[i][q, :, j]); self.m[:, i] = V[q, i, j]
    def tell(self, j, v, like, other): t = np.full(2 * R + 1, np.log(other)); t[self.look(v - self.f[j])] = np.log(like); self.G[j] += t
    def slid(self, j, v): t = np.full(2 * R + 1, np.log(.004)); t[self.look(np.array([v - 1, v + 1]) - self.f[j])] = np.log((1 - EXACT) * .4); t[self.look(v - self.f[j])] = np.log(EXACT); self.G[j] += t
    def played(self, cur):
        """keep the tune as it is; change a note only when at least 70% of the possible tunes agree on another one"""
        d = self.m - cur; u = U[(d[:, :, None] == U).sum(1).argmax(1)]; v = self.m - u[:, None]; lo = v.min(); b = np.array([np.bincount(v[:, i] - lo).argmax() for i in range(self.n)]) + lo; return np.where((v == b).mean(0) >= .7, b, cur)

if __name__ == "__main__":
    if sys.argv[1] != "all":
        g = int(sys.argv[1]); O = []
        for k, N, y0, y in PL.cases()[g::3]:
            c, on, du = np.array([x["cents"] for x in N]), np.array([x["on"] for x in N]), np.array([x["off"] - x["on"] for x in N]); n = len(c); true = y0 + np.where(y != 99, y, 0); B = PE.Tunes(c, on, du, np.random.default_rng([7, *k.encode()]), y0); [B.sweep() for _ in range(5)]; start = B.best()[0]; d = true - start; u, q = np.unique(d, return_counts=True); want = true - u[q.argmax()]
            for ear, (hit, exact) in PE.EARS.items():
                for way in WAYS:
                    L = np.random.default_rng([9, *k.encode()]); T = Tunes(c, on, du, np.random.default_rng([11, *k.encode()]), start) if way != "editor" else None; cur = start.copy(); at = 0; o = dict(k=k, ear=ear, way=way); o["0"] = float(TS.right(y, cur - y0)); o["none"] = float(TS.right(y, T.played(cur) - y0)) if T else o["0"]
                    for r in range(1, 11):
                        for j in [*range(at, n), *range(at)]:
                            if L.random() < (hit if cur[j] != want[j] else PE.FALSE):
                                got = want[j] if L.random() < exact else want[j] + L.choice([-2, -1, 1, 2], p=[.1, .4, .4, .1]); at = (j + 1) % n
                                if T: T.slid(j, got); cur = cur.copy(); cur[j] = got
                                else: cur[j] = got
                                break
                            if way == "quiet": T.tell(j, cur[j], 1 - PE.FALSE, 1 - HIT)
                        if T: [T.sweep() for _ in range(8)]; cur = T.played(cur)
                        if r in PE.ASK: o[str(r)] = float(TS.right(y, cur - y0))
                    O.append(o)
        (PL.OUT / f"same_{g}.json").write_text(json.dumps(O)); print(g, len(O))
    else:
        O = [o for g in range(3) for o in json.loads((PL.OUT / f"same_{g}.json").read_text())]; rng = np.random.default_rng(0); res = {}
        for e in PE.EARS:
            G = {w: {o["k"]: o for o in O if o["ear"] == e and o["way"] == w} for w in WAYS}; ks = sorted(G["editor"]); ix = rng.integers(0, len(ks), (4000, len(ks)))
            for w, D in G.items(): res[f"{e} {w}"] = [round(100 * float(np.mean([D[k][str(s)] for k in ks])), 1) for s in PE.ASK]; print(f"{e:7s}{w:8s}", res[f"{e} {w}"], "no answers yet:", round(100 * float(np.mean([o["none"] for o in D.values()])), 1))
            for w in WAYS[1:]:
                for s in ("3", "6", "10"): d = np.array([G[w][k][s] - G["editor"][k][s] for k in ks]); v = (100 * np.r_[d.mean(), np.percentile(d[ix].mean(1), [2.5, 97.5])]).round(1).tolist(); res[f"{e} {w}-editor {s}"] = v; print("    ", w, "- editor", s, v)
        (PL.OUT / "same.json").write_text(json.dumps(res, indent=1))
