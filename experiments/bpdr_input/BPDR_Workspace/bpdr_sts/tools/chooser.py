"""Which semitone did they mean? A small Transformer over the notes of one recording. Rules in PLAN.md (NOTE CHOOSER).
python tools/chooser.py prepare PART OF | train A|B PERSON SEED | score"""
import json, sys, time
try: from sure_gate import *
except ImportError:                                  # the Python for the graphics chip: training only
    from pathlib import Path; import numpy as np, torch; R = Path(__file__).resolve().parents[1]; O11 = R / "results/sure_notes"
import torch.nn as nn, torch.nn.functional as F
O16 = R / "results/chooser"; (O16 / "notes").mkdir(parents=True, exist_ok=True); CLASSES = 5; NUM = 11; DEV = "xpu" if getattr(torch, "xpu", None) and torch.xpu.is_available() else "cpu"
def facts(T, t, f, v, e):
    """plain numbers for each note; only distances to the nearest semitone and movement, never the pitch itself"""
    s = 12 * np.log2(np.where(np.asarray(v, bool) & (np.nan_to_num(f) > 0), np.nan_to_num(f), np.nan) / 440) + 69; X = []
    for i, (a, d, p) in enumerate(T):
        def mid(u, w): q = s[(t >= a + u * d) & (t < a + w * d)]; q = q[np.isfinite(q)]; return float(np.clip(np.median(q) - p, -1.5, 1.5)) if len(q) else 0.
        k = (t >= a + .15 * d) & (t < a + .9 * d); q = s[k]; q = q[np.isfinite(q)]; b = T[i + 1, 0] - a if i + 1 < len(T) else d; r = p - np.round(p); X.append([np.sin(2 * np.pi * p), np.cos(2 * np.pi * p), 2 * r, np.log(max(d, .03) / .3), np.log(max(b, .03) / .3), mid(.05, .3), mid(.35, .65), mid(.7, .95), min(1., float(np.std(q))) if len(q) else 1., len(q) / max(1, k.sum()), float(np.clip((np.max(e[k]) - np.percentile(e, 95)) / 20, -2, 1)) if k.any() else -2.])
    return np.array(X, np.float32).reshape(-1, NUM)
def prepare(i, m):
    torch.set_num_threads(1)
    for k in RD.ready("train")[i::m] + RD.ready("dev")[i::m]:
        f = O16 / f"notes/{k}.npz"
        if f.is_file(): continue
        z = np.load(RD.OUT / f"{k}.npz"); M, cut = left(k)
        with torch.no_grad(): P = torch.sigmoid(M(torch.from_numpy(z["x"][: len(z["x"]) // 2 * 2].astype(np.float32))[None]))[0].numpy()
        N = HR.with_pitch(HR.to_notes(P[:, 0], P[:, 1], cut), z["t"], z["f"], z["v"], z["e"]); T = AR([[n["on"], n["off"] - n["on"], n["cents"] / 100 + 69] for n in N]); L_ = z["T"]
        if len(T) < 3: continue
        j = np.abs(T[:, None, 0] - L_[None, :, 0]).argmin(1); y = np.where(np.abs(T[:, 0] - L_[j, 0]) <= .1, L_[j, 2], np.nan); ok = np.isfinite(y)
        if ok.sum() < 3: continue
        q = np.round(T[:, 2]) - y; y = y + np.round(np.median(T[ok, 2] - y[ok])); np.savez(f, T=T, x=facts(T, z["t"], z["f"], z["v"], z["e"]), y=y)
class Chooser(nn.Module):
    """attention between notes knows the interval between them (exact, in semitones), and how many notes lie between"""
    def __init__(self, d=96, heads=4, layers=3, drop=.15):
        super().__init__(); self.h = heads; self.inp = nn.Sequential(nn.Linear(NUM, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d)); self.pair = nn.Sequential(nn.Linear(12 + 6, 48), nn.GELU(), nn.Linear(48, heads)); self.val = nn.Linear(12 + 6, d)
        self.L = nn.ModuleList([nn.ModuleDict(dict(n1=nn.LayerNorm(d), q=nn.Linear(d, 3 * d), o=nn.Linear(d, d), n2=nn.LayerNorm(d), f=nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d)))) for _ in range(layers)]); self.drop = nn.Dropout(drop); self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, CLASSES))
    def forward(self, x, p, ok):
        """x: notes x numbers, p: hummed pitch in semitones, ok: real note (not filling)"""
        g = p[:, :, None] - p[:, None, :]; w = 2 * np.pi * g; k = torch.arange(1, 7, device=x.device); c = 2 * np.pi * g[..., None] * k / 12; i = torch.arange(x.shape[1], device=x.device); n = (i[:, None] - i[None]).float()[None].expand_as(g); E = torch.cat([torch.sin(c), torch.cos(c), torch.sin(w)[..., None], torch.cos(w)[..., None], (g / 12).clamp(-2, 2)[..., None], torch.exp(-g.abs())[..., None], torch.exp(-n.abs() / 3)[..., None], (n / 16).clamp(-1.5, 1.5)[..., None]], -1); B = self.pair(E).permute(0, 3, 1, 2).masked_fill(~ok[:, None, None], -1e4); V = self.val(E); h = self.inp(x)
        for l in self.L:
            q, k_, v = (z.view(*z.shape[:2], self.h, -1).transpose(1, 2) for z in l["q"](l["n1"](h)).chunk(3, -1)); a = self.drop(((q @ k_.transpose(2, 3)) / q.shape[-1] ** .5 + B).softmax(-1)); u = V.view(*V.shape[:3], self.h, -1); z = a @ v + torch.einsum("bhij,bijhd->bhid", a, u); h = h + self.drop(l["o"](z.transpose(1, 2).flatten(2))); h = h + self.drop(l["f"](l["n2"](h)))
        return self.out(h)
def load(k): z = np.load(O16 / f"notes/{k}.npz"); return dict(k=k, T=z["T"], x=z["x"], y=z["y"])
def short(r, T=10.):
    """only what the method sees: the first 10 s; the key shift of the answer is found again on that part"""
    k = r["T"][:, 0] + r["T"][:, 1] < T; q = dict(r, T=r["T"][k], x=r["x"][k].copy(), y=r["y"][k]); q["x"][-1:, 4] = q["x"][-1:, 3]; ok = np.isfinite(q["y"]); q["y"] = q["y"] + (np.round(np.median((q["T"][:, 2] - q["y"])[ok])) if ok.any() else 0); return q
def tunes():
    """POP909 melodies: start, length, semitone (beats turned into seconds)"""
    import pickle; f = O16 / "pop.pkl"
    return pickle.loads(f.read_bytes())
def made(T, rng):
    """a melody hummed by a made-up person: drift, own tuning, wrong notes; for learning only"""
    n = len(T); s = rng.uniform(.1, .38); e = rng.normal(0, s, n) + np.cumsum(rng.normal(0, .06, n)) * rng.uniform(0, 1) + rng.uniform(-.5, .5) + np.where(rng.random(n) < .04, rng.choice([-1, 1], n), 0); g = np.r_[np.diff(T[:, 2]), 0]; e = e - .06 * np.sign(np.r_[0, g[:-1]]) * rng.uniform(0, 2); c = T[:, 2] + e; q = T.copy(); q[:, 2] = c; r = c - np.round(c); b = np.r_[np.diff(T[:, 0]), T[-1, 1]]; w = rng.normal(0, .15, (n, 3)); X = np.c_[np.sin(2 * np.pi * c), np.cos(2 * np.pi * c), 2 * r, np.log(np.maximum(T[:, 1], .03) / .3), np.log(np.maximum(b, .03) / .3), w, np.abs(rng.normal(.2, .1, n)), rng.uniform(.8, 1, n), rng.uniform(-.8, 0, n)]
    return dict(T=q, x=X.astype(np.float32), y=T[:, 2] + np.round(np.median(c - T[:, 2])))
def batch(L, rng, size=24, n=40, real=True):
    X, P, Y, M = torch.zeros(size, n, NUM), torch.zeros(size, n), torch.full((size, n), -1), torch.zeros(size, n, dtype=torch.bool)
    for b in range(size):
        r = L[rng.integers(len(L))]
        if not real: r = made(r, rng)
        m = len(r["T"]); a = int(rng.integers(0, max(1, m - n + 1))); s = slice(a, a + n); p, x, y = r["T"][s, 2].copy(), r["x"][s].copy(), r["y"][s]
        if real and rng.random() < .5:                                                                   # the same hum by somebody tuned a little higher or lower
            h = rng.uniform(-.5, .5); o = p + h; k = np.round(np.nanmedian(o - y)); p, y = o, y + k; x[:, 0], x[:, 1], x[:, 2] = np.sin(2 * np.pi * p), np.cos(2 * np.pi * p), 2 * (p - np.round(p))
        x[:, 3:5] += rng.normal(0, .15); c = np.where(np.isfinite(y), y - np.round(p) + 2, -1); c = np.where((c >= 0) & (c < CLASSES), c, -1); k = len(p); X[b, :k], P[b, :k], Y[b, :k], M[b, :k] = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(p.astype(np.float32)), torch.from_numpy(c.astype(int)), True
    return X, P, Y, M
def ask(M, r):
    with torch.no_grad(): return M(torch.from_numpy(r["x"])[None], torch.from_numpy(r["T"][:, 2].astype(np.float32))[None], torch.ones(1, len(r["T"]), dtype=torch.bool))[0].softmax(-1).numpy()
def learn(L, arm, seed, steps=1000):
    torch.manual_seed(seed); rng = np.random.default_rng([seed, 5]); M = Chooser().to(DEV); first = O16 / f"made_{seed}.pt"
    if arm == "B" and first.is_file(): M.load_state_dict(torch.load(first, weights_only=True))
    for part, S, n in ([("made", tunes(), 1500)] if arm == "B" and not first.is_file() else []) + [("real", L, steps)]:
        opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=.03); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3 if part == "made" or arm == "A" else 8e-4, n, pct_start=.1); t = time.time(); tot = 0.; M.train()
        for i in range(1, n + 1):
            X, P, Y, K = (z.to(DEV) for z in batch(S, rng, real=part == "real")); l = F.cross_entropy(M(X, P, K).flatten(0, 1), Y.flatten(), ignore_index=-1, label_smoothing=.03); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); tot += l.detach()
            if i % 250 == 0: print(part, i, round(float(tot) / 250, 3), round((time.time() - t) / i, 3), "s a step", flush=True); tot = 0.
        if part == "made": torch.save({k: v.cpu() for k, v in M.state_dict().items()}, first)
    return M.cpu().eval()
def tested(part): return json.loads((O11 / "split.json").read_text())[part]
def train(arm, w, seed, part="gate"):
    if (O16 / f"{part}_{arm}_{w}_{seed}.json").is_file(): return
    torch.set_num_threads(int(__import__("os").environ.get("THREADS", 3))); Q = [k for k in tested(part) if k[:3] == w and (O16 / f"notes/{k}.npz").is_file()]; songs = {k.split("_")[1] for k in Q}; shut = set(tested("test2")); L = [load(p.stem) for p in sorted((O16 / "notes").glob("*.npz")) if p.stem[:3] != w and p.stem.split("_")[1] not in songs and p.stem not in shut]; print(w, "learns from", len(L), "tested on", len(Q), flush=True); M = learn(L, arm, seed); torch.save(M.state_dict(), O16 / f"{part}_{arm}_{w}_{seed}.pt"); (O16 / f"{part}_{arm}_{w}_{seed}.json").write_text(json.dumps({k: ask(M, short(load(k))).round(4).tolist() for k in Q})); print("size", sum(p.numel() for p in M.parameters()))
CUTS = (0., .5, .6, .7, .8, .9)
def changes(P, cut): c = P.argmax(1) - 2; return np.where(P.max(1) >= cut, c, 0)
def score(part="gate"):
    """right semitone, first 10 s. The cut for a person is the one that was best for the OTHER people."""
    import collections; rng = np.random.default_rng(0); ci = lambda g: np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1).tolist()
    for arm in "AB":
        G = collections.defaultdict(list)
        for p in sorted(O16.glob(f"{part}_{arm}_*.json")):
            for k, v in json.loads(p.read_text()).items(): G[k].append(np.array(v))
        if not G: continue
        D = collections.defaultdict(list)
        for k, v in G.items():
            r = short(load(k)); ok = np.isfinite(r["y"])
            if ok.any(): P = np.mean(v, 0); b = np.round(r["T"][:, 2]); a = (b == r["y"])[ok]; D[k[:3]].append((a, [(b + changes(P, c) == r["y"])[ok] for c in CUTS]))
        W_ = sorted(D); M_ = np.array([[np.mean([100 * (n[i].mean() - a.mean()) for a, n in D[w]]) for i in range(len(CUTS))] for w in W_]); pick = [int(np.delete(M_, i, 0).mean(0).argmax()) if len(W_) > 1 else 1 for i in range(len(W_))]; g = np.array([M_[i, c] for i, c in enumerate(pick)]); h = sum((n[pick[i]] & ~a).sum() for i, w in enumerate(W_) for a, n in D[w]); u = sum((a & ~n[pick[i]]).sum() for i, w in enumerate(W_) for a, n in D[w]); base = np.array([100 * np.mean([a.mean() for a, _ in D[w]]) for w in W_])
        print(f"arm {arm}: {len(G)} hums, runs {min(len(v) for v in G.values())}-{max(len(v) for v in G.values())}, by person: rounding {base.mean():.1f}, chooser {(base + g).mean():.1f}, gain {g.mean():+.1f} {ci(g)} | notes helped {h} harmed {u} | cut", {w: CUTS[c] for w, c in zip(W_, pick)}, "gain", dict(zip(W_, g.round(1).tolist())), "| best cut for all", CUTS[int(M_.mean(0).argmax())])
        (O16 / f"cuts_{arm}.json").write_text(json.dumps(dict({w: CUTS[c] for w, c in zip(W_, pick)}, all=CUTS[int(M_.mean(0).argmax())])))
if __name__ == "__main__":
    a = sys.argv
    if a[1] == "prepare": prepare(int(a[2]), int(a[3]))
    elif a[1] == "train":
        for w in (sorted({k[:3] for k in tested(*(a[5:6] or ["gate"]))}) if a[3] == "all" else [a[3]]): train(a[2], w, int(a[4]), *(a[5:6]))
    else: score(*(a[2:3]))
