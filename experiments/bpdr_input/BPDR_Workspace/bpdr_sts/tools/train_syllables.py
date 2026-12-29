"""Trains the syllable finder (../tune_helper/tune_helper/syllables.py). python tools/train_syllables.py"""
import sys, time
from clear_words import *
import torch
from torch import nn
from tune_helper import syllables as Y
VOW = {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}; CHECK = {"KENN", "SAMF"}
def score(L, cut):
    h = f = m = 0
    for P, T in L:
        got = [a for a, _ in Y.vowels(P, cut)]; used = set()
        for t in T: k = min((i for i in range(len(got)) if i not in used), key=lambda i: abs(got[i] - t), default=None); ok = k is not None and abs(got[k] - t) <= .05; h += ok; m += not ok; used |= {k} if ok else set()
        f += len(got) - len(used)
    return 100 * 2 * h / max(1, 2 * h + f + m), 100 * h / max(1, h + m)
if __name__ == "__main__":
    torch.manual_seed(0); torch.set_num_threads(6); rng = np.random.default_rng(0); A = []; t0 = time.time()
    for p in sorted(D.glob("*/read/*.wav")):
        x = sound(p); X = Y.mel(x); V = [(a, b) for q, a, b in phones(p.with_suffix(".txt")) if q in VOW]; G = np.zeros((len(X), 2), np.float32); t = np.arange(len(X)) * Y.HOP / 22050
        for a, b in V: G[:, 0] = np.maximum(G[:, 0], np.exp(-.5 * ((t - a) / .012) ** 2)); G[(t >= a) & (t < b), 1] = 1
        A.append((p.parent.parent.name, X, G, [a for a, _ in V]))
    print(len(A), "files", round(sum(len(q[1]) for q in A) / 6000, 1), "min", sum(len(q[3]) for q in A), "vowels", round(time.time() - t0), "s", flush=True); tr = [q for q in A if q[0] not in CHECK]; va = [q for q in A if q[0] in CHECK]; m = Y.net(); print(sum(p.numel() for p in m.parameters()), "numbers"); o = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2); best = (0,); n = 400; w = np.array([len(q[1]) for q in tr], float); w /= w.sum(); steps = 1500; sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps)
    for k in range(1, steps + 1):
        X, G = [], []
        for i in rng.choice(len(tr), 24, p=w): a = int(rng.integers(0, len(tr[i][1]) - n)); z = tr[i][1][a:a + n]; X.append(np.maximum(z + rng.normal(0, .12, (1, 48)) + np.linspace(-1, 1, 48)[None] * rng.normal(0, .15), rng.uniform(-3, -.9)) + rng.normal(0, .05, z.shape)); G.append(tr[i][2][a:a + n])
        m.train(); y = m(torch.from_numpy(np.array(X, np.float32))); g = torch.from_numpy(np.array(G)); l = nn.functional.binary_cross_entropy_with_logits(y[..., 0], g[..., 0], pos_weight=torch.tensor(4.)) + nn.functional.binary_cross_entropy_with_logits(y[..., 1], g[..., 1]); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step()
        if k % 250 == 0:
            m.eval()
            with torch.no_grad(): P = [(torch.sigmoid(m(torch.from_numpy(q[1])[None]))[0].numpy(), q[3]) for q in va]
            c = max((*score(P, c), c) for c in np.arange(.2, .8, .05)); print(k, round(l.item(), 3), "vowel starts within 50 ms: F1", round(c[0], 1), "found", round(c[1], 1), "cut", round(c[2], 2), round(time.time() - t0), "s", flush=True)
            if c[0] > best[0]: best = c; np.savez(Y.FILE, cut=c[2], **{a: b.numpy() for a, b in m.state_dict().items()})
    from bpdr_sts.decomposition import extract_disentangled_prosody as E, extract_f0_independent as F
    h = f = M = 0
    for q in va[:4]:
        x = sound(D / q[0] / "read" / f"{[p for p in sorted((D / q[0] / 'read').glob('*.wav'))][va.index(q) % 4].name}"); t, z, v, _ = F(x.astype(np.float32), 22050); got = [s.vowel_core_start_s for s in E(x, 22050, t, z, v)["spans"]]; T = q[3]; k = sum(min((abs(a - b) for a in got), default=9) <= .05 for b in T); h += k; M += len(T); f += len(got)
    print("the way we have, same people: found", round(100 * h / M, 1), "of", M, "marks", f)
