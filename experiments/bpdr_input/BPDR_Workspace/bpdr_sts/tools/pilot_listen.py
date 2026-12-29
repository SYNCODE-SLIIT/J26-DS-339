"""Pilot, no training: can a person who hums badly give us the meant tune by LISTENING? A simulated listener hears two versions of a short part and says which is closer to the tune in their head.
Every way of asking uses the same chances over tunes; only the choice of the question differs. python tools/pilot_listen.py PART(0-2) | all
The mistakes in the hums and the listener are simulated: this shows what is possible, not what people do."""
import json, pickle, sys
import numpy as np
from bpdr_sts.full_speed import full_speed; full_speed()
import reader_data as RD, train_key as TK, one_try_reader as OT, teacher_small as TS
from bpdr_sts import meant_notes as MN
from bpdr_sts.note_repair import PROFILES
OUT = RD.R / "results/reader/listen"; P, SD = 300, np.array([30., 60., 90., 130.]); KEYS = np.stack([np.roll(np.log(np.asarray(PROFILES[m]) / np.sum(PROFILES[m])), k) for m in ("major", "minor") for k in range(12)]); ASK = (0, 3, 6, 10); W = 4

def far(a, b, ok=None):
    """how different two short parts sound, whatever the starting pitch: the last axis is notes"""
    d = np.asarray(a) - b; ok = np.ones(d.shape[-1], bool) if ok is None else ok; d = d[..., ok]
    return np.min(np.stack([np.minimum(np.abs(d - d[..., [i]]), 3).sum(-1) for i in range(d.shape[-1])]), 0) if ok.any() else np.zeros(d.shape[:-1])

def says_a(da, db, skill): return .03 + .94 / (1 + np.exp(-skill * (db - da)))

class Tunes:
    """P possible tunes with key, tuning, drift and size of the person's mistakes, kept in line with the hum and the answers"""
    def __init__(self, c, on, dur, rng, skill):
        self.c, self.r, self.sk, self.n = c / 100 + 69, rng, skill, len(c); self.pos = (on - on[0]) / max(1e-6, on[-1] - on[0]) - .5; self.w = np.clip(dur / .25, .4, 1); self.A = []; self.t = rng.uniform(-.5, .5, P); self.d = np.zeros(P); self.s = np.full(P, .6); self.k = rng.integers(0, 24, P); self.m = np.round(self.c[None] - self.t[:, None]).astype(int); [self.sweep() for _ in range(25)]
    def pick(self, L): return (L + self.r.gumbel(size=L.shape)).argmax(1)
    def sweep(self):
        q = np.arange(P); e = self.c - self.m; self.k = self.pick(KEYS[:, self.m % 12].transpose(1, 0, 2).sum(2) * .8)
        for g, a in ((np.linspace(-.5, .5, 11), "t"), (np.linspace(-1, 1, 9), "d")):
            o = e - (self.d[:, None] * self.pos if a == "t" else self.t[:, None]); f = o[:, None] - (g[None, :, None] if a == "t" else g[None, :, None] * self.pos); setattr(self, a, g[self.pick(-(f ** 2).sum(2) / (2 * self.s[:, None] ** 2) - (np.abs(g) if a == "d" else 0))])
        o = e - self.t[:, None] - self.d[:, None] * self.pos; self.s = SD[self.pick(-(o ** 2).sum(1)[:, None] / (2 * (SD / 100) ** 2) - self.n * np.log(SD / 100))] / 100
        for i in range(self.n):
            z = self.c[i] - self.t - self.d * self.pos[i]; v = np.round(z).astype(int)[:, None] + np.arange(-3, 4); L = -(z[:, None] - v) ** 2 / (2 * self.s[:, None] ** 2) + .8 * KEYS[self.k[:, None], v % 12]
            for j in (i - 1, i + 1):
                if 0 <= j < self.n: L = L - .25 * np.abs(v - self.m[:, [j]])
            for a, x, y, u in self.A:
                if a <= i < a + len(x): M = np.repeat(self.m[:, None, a:a + len(x)], 7, 1); M[:, :, i - a] = v; p = says_a(far(M, x), far(M, y), self.sk); L = L + np.log(p if u else 1 - p)
            self.m[:, i] = v[q, self.pick(L)]
    def best(self):
        m = self.m; f = far(m[:60, None], m[None, :120]).mean(1); b = m[f.argmin()]; d = m - b; s = np.array([np.bincount(x + 30, minlength=61).argmax() - 30 for x in np.clip(d, -30, 30)]); v = m - s[:, None]; out = np.array([np.bincount(v[:, i]).argmax() for i in range(self.n)]); return out, (v == out).mean(0)
    def tell(self, q, u): self.A.append((*q, u)); [self.sweep() for _ in range(4)]

def gain(T, a, x, y):
    p = says_a(far(T.m[:, a:a + len(x)], x), far(T.m[:, a:a + len(x)], y), T.sk); h = lambda z: -(z * np.log(z) + (1 - z) * np.log(1 - z)); return h(p.mean()) - h(p).mean()

def question(T, way):
    """(first note, version A, version B)"""
    n, r, w = T.n, T.r, min(W, T.n); b, s = T.best()
    if way == "ours":                                                  # the two versions whose answer should tell us most
        C = []
        for a in range(n - w + 1):
            u, c = np.unique(T.m[:, a:a + w] - T.m[:, [a]], axis=0, return_counts=True); u = u[np.argsort(-c)[:5]]; C += [(a, u[i] + b[a], u[j] + b[a]) for i in range(len(u)) for j in range(i)]
        return max(C, key=lambda q: gain(T, *q)) if C else None
    i = int(r.integers(n)) if way == "random" else int(s.argmin()); a = int(np.clip(i - 1, 0, n - w)); d = T.m[:, i] - b[i]; d = d[(d != 0) & (np.abs(d) < 6)]; e = int(np.bincount(d + 6).argmax() - 6) if len(d) else 1; x = b[a:a + w].copy(); y = x.copy(); y[i - a] += e; return a, x, y

def cases():
    dev = RD.songs("dev"); R = {r["k"]: r for r in TK.prepare() if r["k"].split("_")[1] in dev}; seen, C = set(), []
    for q in OT.samples()["bad"]:
        s = q["k"].split("_")[1]
        if q["k"] in R and s not in seen:
            N = TK.bad(R[q["k"]])["notes"]; y0 = MN.views(N)[1]
            if len(y0) == len(q["y"]): seen.add(s); C.append((q["k"], N, y0, q["y"]))
    return C

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] != "all":
        g = int(sys.argv[1]); O = []
        for k, N, y0, y in cases()[g::3]:
            c, on, du = np.array([x["cents"] for x in N]), np.array([x["on"] for x in N]), np.array([x["off"] - x["on"] for x in N]); ok = y != 99; true = y0 + np.where(ok, y, 0); score = lambda m: float(TS.right(y, m - y0))
            for real, tag in ((3.0, "good"), (1.2, "middle"), (.5, "poor")):      # how well the simulated person hears; we always assume "middle"
                for way in ("ours", "least_sure", "random"):
                    if tag != "middle" and way == "random": continue
                    rng = np.random.default_rng([7, *k.encode()]); T = Tunes(c, on, du, rng, 1.2); L = np.random.default_rng([8, *k.encode()]); o = dict(k=k, ear=tag, way=way, app=score(y0)); o["0"] = score(T.best()[0])
                    for i in range(1, max(ASK) + 1):
                        q = question(T, way); a, x, z = q; w = slice(a, a + len(x)); p = says_a(far(x, true[w], ok[w]), far(z, true[w], ok[w]), real); T.tell(q, bool(L.random() < p))
                        if i in ASK: o[str(i)] = score(T.best()[0])
                    O.append(o)
        (OUT / f"part_{g}.json").write_text(json.dumps(O)); print(g, len(O))
    else:
        O = [o for g in range(3) for o in json.loads((OUT / f"part_{g}.json").read_text())]; rng = np.random.default_rng(0); res = {}
        for t in ("good", "middle", "poor"):
            G = {w: {o["k"]: o for o in O if o["ear"] == t and o["way"] == w} for w in ("ours", "least_sure", "random")}; ks = sorted(G["ours"]); ix = rng.integers(0, len(ks), (4000, len(ks)))
            for w, D in G.items():
                if D: res[f"{t} {w}"] = {s: round(100 * float(np.mean([D[k][s] for k in ks])), 1) for s in ("app", "0", "3", "6", "10")}
            for s in ("6", "10"): d = np.array([G["ours"][k][s] - G["least_sure"][k][s] for k in ks]); res[f"{t} ours-least_sure {s}"] = (100 * np.r_[d.mean(), np.percentile(d[ix].mean(1), [2.5, 97.5])]).round(1).tolist()
        res["hums"] = len(ks); (OUT / "pilot.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
