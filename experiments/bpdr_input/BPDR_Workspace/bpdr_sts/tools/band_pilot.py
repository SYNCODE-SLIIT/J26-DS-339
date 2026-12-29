"""Learn from the band: from the voice alone, which notes does the band play? python tools/band_pilot.py prepare PART OF | train FOLD.. | all"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np, torch, soundfile as sf
from torch import nn
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); O = R / "results/race/ideas"; D = R.parent / "datasets/mir_1k/files/MIR-1K/UndividedWavfile"; ST = .25; WI = 80
def voice(t, f, v, end, move=None):
    """per quarter second: how long each of the 12 notes was sung, voiced share, how often a new note starts. Tuning of the singer removed."""
    v = np.asarray(v, bool) & (np.nan_to_num(f) > 0); m = np.where(v, 69 + 12 * np.log2(np.where(v, f, 440.) / 440), 0.); u = np.angle(np.exp(2j * np.pi * m[v]).mean()) / 2 / np.pi if v.any() else 0.; m = m - (u if move is None else -move); n = int(end / ST); X = np.zeros((n, 14), np.float32); i = np.clip((t / ST).astype(int), 0, n - 1); c = np.bincount(i, minlength=n) + 1e-6; lo = np.floor(m); w = m - lo
    np.add.at(X, (i[v], (lo[v] % 12).astype(int)), 1 - w[v]); np.add.at(X, (i[v], ((lo[v] + 1) % 12).astype(int)), w[v]); X[:, 12] = np.bincount(i, weights=v, minlength=n); r = np.round(m); X[1:, 13] = 0; np.add.at(X[:, 13], i[1:][v[1:] & (~v[:-1] | (r[1:] != r[:-1]))], 1); X[:, :13] /= c[:, None]; X[:, 13] /= 5; return X
def prepare(part, of):
    import librosa
    from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    res = []
    for p in sorted(D.glob("*.wav"))[part::of]:
        x, sr = sf.read(p, dtype="float32"); y, _ = pre(x[:, 1], sr); t, f, v = F(y, sr)[:3]; X = voice(t, f, v, len(x) / sr); b = librosa.resample(x[:, 0], orig_sr=sr, target_sr=22050); C = librosa.feature.chroma_cqt(y=b, sr=22050, hop_length=512, norm=None); n = len(X); i = np.clip((np.arange(C.shape[1]) * 512 / 22050 / ST).astype(int), 0, n - 1); Y = np.stack([np.bincount(i, weights=c, minlength=n) for c in C], 1); Y = np.maximum(Y - np.median(Y, 1, keepdims=True), 0); loud = Y.sum(1) > .05 * np.median(Y.sum(1)); Y = (Y + 1e-9) / (Y + 1e-9).sum(1, keepdims=True); res.append(dict(k=p.stem, who=p.stem.split("_")[0], X=X, Y=Y.astype(np.float32), ok=loud))
    (O / f"band_{part}.pkl").write_bytes(pickle.dumps(res)); print(part, len(res), flush=True)
def groups(L):
    """songs with the same backing (at any time shift, any key) belong together"""
    n = len(L); g = list(range(n)); Z = [(lambda y: (y - y.mean(1, keepdims=True)) / (np.linalg.norm(y - y.mean(1, keepdims=True)) + 1e-9))(r["Y"]) for r in L]; N = 1024; Fz = np.array([np.fft.rfft(z, N, 0) for z in Z])
    for i in range(n):
        for q in range(12): m = np.fft.irfft((np.roll(Fz[i], q, 1)[None].conj() * Fz).sum(2), N, 1).max(1); [g.__setitem__(slice(None), [min(g[i], g[j]) if a in (g[i], g[j]) else a for a in g]) for j in np.where(m > .6)[0] if g[j] != g[i]]
    return np.array(g)
def load(): L = sorted((r for p in sorted(O.glob("band_?.pkl")) for r in pickle.loads(p.read_bytes())), key=lambda r: r["k"]); return L, groups(L)
def folds(L, g):
    """test = some singers; training = other singers and other backings"""
    ws = sorted({r["who"] for r in L}); ws = [ws[i] for i in np.random.default_rng(1).permutation(len(ws))]; out = []
    for w in np.array_split(ws, 5): te = [i for i, r in enumerate(L) if r["who"] in w]; bad = set(g[te]); out.append((te, [i for i in range(len(L)) if i not in te and g[i] not in bad]))
    return out
class Band(nn.Module):
    def __init__(self, d=48): super().__init__(); self.a = nn.Sequential(nn.Linear(14, d), nn.GELU(), nn.Dropout(.2)); self.g = nn.GRU(d, d, 2, batch_first=True, bidirectional=True, dropout=.2); self.o = nn.Sequential(nn.Dropout(.2), nn.Linear(2 * d, 1))
    def forward(self, X):
        b, n, _ = X.shape; Z = torch.stack([torch.cat([torch.roll(X[..., :12], -k, 2), X[..., 12:]], 2) for k in range(12)], 1).reshape(b * 12, n, 14); return self.o(self.g(self.a(Z))[0]).reshape(b, 12, n).transpose(1, 2)
def train(f, steps=500):
    torch.set_num_threads(3); torch.manual_seed(f); L, g = load(); tr = folds(L, g)[f][1] if f < 5 else list(range(len(L))); rng = np.random.default_rng(f); M = Band(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, steps, pct_start=.1); t0 = time.time()
    for s in range(steps):
        A, B, K = [], [], []
        for i in rng.choice(tr, 12): r = L[i]; a = rng.integers(0, max(1, len(r["X"]) - WI)); A.append(r["X"][a:a + WI]); B.append(r["Y"][a:a + WI]); K.append(r["ok"][a:a + WI])
        A, B, K = (torch.from_numpy(np.stack(z)) for z in (A, B, K)); l = -((B * torch.log_softmax(M(A), 2)).sum(2) * K).sum() / K.sum(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
    torch.save(M.state_dict(), O / f"bandmodel_{f}.pt"); print("fold", f, "songs", len(tr), "loss", round(l.item(), 3), f"{(time.time() - t0) / steps:.2f} s a step", flush=True)
KS = np.array([[6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]])
def key(X): h = X[:, :12].sum(0); s = [np.corrcoef(np.roll(KS[m], k), h)[0, 1] for m in (0, 1) for k in range(12)]; return int(np.argmax(s)) % 12, int(np.argmax(s)) // 12
def smooth(X, w): k = np.exp(-.5 * (np.arange(-24, 25) * ST / w) ** 2); Z = np.stack([np.convolve(X[:, j], k, "full")[24:-24] for j in range(12)], 1) + .02 * k.sum(); return Z / Z.sum(1, keepdims=True)
def profile(L, tr): P = np.zeros((2, 12)); [P.__setitem__(m, P[m] + np.roll(r["Y"].mean(0), -k)) for r in (L[i] for i in tr) for k, m in [key(r["X"])]]; return (P + .1) / (P + .1).sum(1, keepdims=True)
def cos(a, b): a = a - 1 / 12; b = b - 1 / 12; return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
def report():
    L, g = load(); print(len(L), "songs", len({r["who"] for r in L}), "people", len(set(g)), "different backings"); S = {}
    def add(n, i, P): r = L[i]; S.setdefault(n, {})[i] = 100 * cos(P, r["Y"])[r["ok"]].mean()
    for f, (te, tr) in enumerate(folds(L, g)):
        M = Band(); M.load_state_dict(torch.load(O / f"bandmodel_{f}.pt", weights_only=True)); M.eval(); pr = profile(L, tr)
        def simple(i, w, a): k, m = key(L[i]["X"]); return a * smooth(L[i]["X"], w) + (1 - a) * np.roll(pr[m], k)[None]
        best = max(((w, a) for w in (.5, 1, 2) for a in (0, .3, .5, .7, 1)), key=lambda q: np.mean([cos(simple(i, *q), L[i]["Y"])[L[i]["ok"]].mean() for i in tr]))
        for i in te:
            with torch.no_grad(): P = torch.softmax(M(torch.from_numpy(L[i]["X"])[None]), 2)[0].numpy()
            add("simple: sung notes", i, simple(i, 1, 1)); add("simple: key profile", i, simple(i, 1, 0)); add("simple: best mix", i, simple(i, *best)); add("BAND MODEL", i, P); add("  same, one answer for the whole song", i, np.repeat(P.mean(0)[None], len(P), 0)); add("  same, moved 7 s", i, np.roll(P, 28, 0))
    ids = sorted(S["BAND MODEL"]); G = np.array([g[i] for i in ids]); u = np.unique(G); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); b = np.array([S["simple: best mix"][i] for i in ids])
    for n, q in S.items(): v = np.array([q[i] for i in ids]); d = v - b; T = np.array([d[G == x].sum() for x in u]); N = np.array([(G == x).sum() for x in u]); print(f"{n:40s} closeness to the band {v.mean():.1f} | over best simple {d.mean():.1f}", np.percentile(T[ix].sum(1) / N[ix].sum(1), [2.5, 97.5]).round(1))
    # carry over to the hums
    import reader_data as RD
    M = Band(); M.load_state_dict(torch.load(O / "bandmodel_5.pt", weights_only=True)); M.eval(); TK = {r["k"]: r for r in __import__("train_key").prepare()}; Q = [r for p in sorted(O.glob("judge_?.pkl")) for r in pickle.loads(p.read_bytes())]; TRI = np.array([[(n - c % 12) % 12 in ((0, 3, 7) if c >= 12 else (0, 4, 7)) for n in range(12)] for c in range(24)]) / 3.; pr = profile(L, range(len(L))); E, U = [], {"band": [], "simple": []}
    for r in Q:
        z = np.load(RD.OUT / f"{r['k']}.npz"); T = TK[r["k"]]["T"]; X = voice(z["t"], z["f"], z["v"], z["t"][-1] + ST); grid = np.arange(T[0, 0], T[-1, 1], .04)[:r["C"].shape[1]]; j = np.clip((grid / ST).astype(int), 0, len(X) - 1); k, m = key(X)
        with torch.no_grad(): P = torch.log_softmax(M(torch.from_numpy(X)[None]), 2)[0].numpy()
        E.append(np.array([(r["P"][:, None] * (r["C"] == c)).sum(0).mean() for c in r["C"]]) / r["P"].sum())
        for n, lp in (("band", P), ("simple", np.log(.5 * smooth(X, 1) + .5 * np.roll(pr[m], k)[None]))): sc = lp @ TRI.T; U[n].append(np.array([sc[j, c].mean() for c in r["C"]]))
    wh = np.array([r["who"] for r in Q]); so = np.array([r["song"] for r in Q]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); N = np.array([(so == x).sum() for x in u]); base = np.array([r["y"][e.argmax()] for r, e in zip(Q, E)]); print(f"\nhums: {len(Q)}, expected {100 * base.mean():.1f}")
    for n, s in U.items():
        W_ = (0, .1, .2, .5, 1, 2, 5); V = np.array([[r["y"][(e + w * a).argmax()] for r, e, a in zip(Q, E, s)] for w in W_]); o = np.zeros(len(Q)); pick = {}
        for w in np.unique(wh): i = V[:, wh != w].mean(1).argmax(); pick[str(w)] = W_[i]; o[wh == w] = V[i, wh == w]
        d = o - base; T = np.array([d[so == x].sum() for x in u]); print(f"with {n:6s} {100 * o.mean():.1f} | over expected {100 * d.mean():.1f}", (100 * np.percentile(T[ix].sum(1) / N[ix].sum(1), [2.5, 97.5])).round(1), "weights", pick, "people", [round(100 * d[wh == w].mean(), 1) for w in np.unique(wh)])
if __name__ == "__main__": a = sys.argv[1:]; report() if a[0] == "all" else prepare(int(a[1]), int(a[2])) if a[0] == "prepare" else [train(int(f)) for f in a[1:]]
