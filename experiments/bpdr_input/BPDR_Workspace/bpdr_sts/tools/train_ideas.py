"""Trains the tune model (../tune_helper/tune_helper/ideas.py). python tools/train_ideas.py"""
import re, sys, time, json, zlib
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools"), str(R.parent / "tune_helper")]
import numpy as np, torch
from torch import nn
from bpdr_sts.one_tune_data import load_more, tune_key
from tune_helper import ideas as I
O = R / "results/ideas"; O.mkdir(exist_ok=True); t0 = time.time(); rng = np.random.default_rng(0); torch.manual_seed(0); torch.set_num_threads(6)
def prepare():
    A = []; seen = {}
    for k, t in sorted(load_more().items()):
        on, off, m = (np.asarray(t[q], int) for q in ("on", "off", "midi"))
        if not 8 <= len(m) <= 60: continue
        key, minor = t.get("key") or tune_key(m, off - on); key = int(key); minor = int(minor); home = key + 12 * int(np.floor((np.percentile(m, 25) - key + 4) / 12)); p = m - home - I.LOW
        if p.min() < 0 or p.max() >= I.SIZE: continue
        song = k.rsplit("_", 1)[0]; sig = tuple(np.diff(m)[:14]); song = seen.setdefault(sig, song); A.append((song, p, on, off - on, minor))      # a copy goes with the song it copies
    return A
def batch(L, idx, full):
    n = max(len(L[i][1]) for i in idx); X = np.zeros((len(idx), n, 10), np.float32); K = np.full((len(idx), n), I.MASK); P = np.zeros((len(idx), n), int); W = np.zeros((len(idx), n), np.float32)
    for j, i in enumerate(idx):
        _, p, on, d, mi = L[i]; q = len(p); r = rng.random(); jit = rng.normal(0, .25, q) if r < .5 else np.zeros(q); X[j, :q] = I.features(np.maximum.accumulate(on + jit + np.arange(q) * 1e-3), np.maximum(.4, d * rng.uniform(.7, 1, q)), on if r >= .5 and not full else None, mi); P[j, :q] = p; K[j, :q] = p
        if full == 2 or (not full and rng.random() < .35): a, b = 0, q
        else: s = int(min(q - 2, rng.integers(3, 13))); a = int(rng.integers(0, q - s + 1)); b = a + s
        K[j, a:b] = I.MASK; W[j, a:b] = 1
    return tuple(torch.from_numpy(z) for z in (X, K, P, W))
if __name__ == "__main__":
    A = prepare(); test = lambda s: zlib.crc32(s.encode()) % 10 == 0; tr = [a for a in A if not test(a[0])]; te = [a for a in A if test(a[0])]; print(len(tr), "pieces to learn,", len(te), "never seen, from", len({a[0] for a in te}), "songs", round(time.time() - t0), "s", flush=True)
    T = np.full((2, I.SIZE, I.SIZE), .05); U = np.full((2, I.SIZE), .05)
    for _, p, *_, mi in tr: np.add.at(T[mi], (p[:-1], p[1:]), 1); np.add.at(U[mi], p, 1)
    T /= T.sum(2, keepdims=True); U /= U.sum(1, keepdims=True); m = I.net(); print(sum(p.numel() for p in m.parameters()), "numbers"); steps = 3000; o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, steps); best = 9.
    def check(full):
        a = b = c = hit = ht = 0.; m.eval()
        with torch.no_grad():
            for s in range(0, min(900, len(te)), 60):
                X, K, P, W = batch(te, range(s, min(len(te), s + 60)), full); L = torch.log_softmax(m(X, K, P), -1); g = torch.gather(L, 2, P[..., None])[..., 0]; a -= float((g * W).sum()); c += float(W.sum()); hit += float(((L.argmax(-1) == P) * W).sum()); mi = X[:, 0, 9].long().numpy(); p = P.numpy(); w = W.numpy() > 0
                for j in range(len(p)):
                    for i in np.flatnonzero(w[j]): q = U[mi[j]] if i == 0 else T[mi[j], p[j, i - 1]]; b -= np.log(q[p[j, i]]); ht += q.argmax() == p[j, i]
        m.train(); return a / c / np.log(2), b / c / np.log(2), 100 * hit / c, 100 * ht / c
    for k in range(1, steps + 1):
        X, K, P, W = batch(tr, rng.integers(0, len(tr), 48), 0); l = (nn.functional.cross_entropy(m(X, K, P).transpose(1, 2), P, reduction="none", label_smoothing=.02) * W).sum() / W.sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step()
        if k % 500 == 0:
            keep = rng.bit_generator.state; rng = np.random.default_rng(5); g, w = check(1), check(2); rng = np.random.default_rng(); rng.bit_generator.state = keep; print(k, round(time.time() - t0), "s | gap: model", round(g[0], 2), "table", round(g[1], 2), "bits, next note right", round(g[2]), "/", round(g[3]), "% | whole tune: model", round(w[0], 2), "table", round(w[1], 2), "bits", flush=True)
            if g[0] + w[0] < best * 2: best = (g[0] + w[0]) / 2; np.savez(I.FILE, **{a: b.numpy() for a, b in m.state_dict().items()}); (O / "result.json").write_text(json.dumps(dict(step=k, gap=g, whole=w)))
    for s in range(3): print(I.three(np.arange(12) * .4, np.full(12, .35), [None] * 12, seed=s)[0])
    print("gap example", I.three(np.arange(12) * .4, np.full(12, .35), [0, 2, 4, 4, None, None, None, None, 4, 2, 2, 0]))
