"""The syllable finder learned only from CC BY 4.0 speech. Rule in PLAN.md. python tools/train_syllables_open.py train | check
Same network and steps as train_syllables.py; saved as results/syllables_open/syllables.npz until it passes."""
import re, sys, time, json
from pathlib import Path
import numpy as np
MODE = sys.argv[1] if __name__ == "__main__" else ""
from train_syllables import *
import soundfile as sf
D5 = R.parent / "datasets/librispeech_train5"; AU = D5 / "audio/LibriSpeech/train-clean-5"; O6 = R / "results/syllables_open"; O6.mkdir(exist_ok=True); OLD = O6 / "syllables_nus_old.npz"; NEW = O6 / "syllables.npz"
PEOPLE = sorted(p.name for p in AU.iterdir() if p.is_dir()) if AU.is_dir() else []; OUT = [PEOPLE[i] for i in np.random.default_rng(8).permutation(len(PEOPLE))[:8]] if PEOPLE else []; CUTP, LASTP = OUT[:3], OUT[3:]
def grid(p):
    """vowels (start, end) of a TextGrid"""
    s = p.read_text(encoding="utf8"); s = s[s.index('"phones"'):]; return [(float(a), float(b)) for a, b, t in re.findall(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "([^"]*)"', s) if re.sub(r"\d", "", t).lower() in VOW]
def wav(f):
    from math import gcd; from scipy.signal import resample_poly
    x, sr = sf.read(f); g = gcd(sr, 22050); return resample_poly(x, 22050 // g, sr // g)
def item(f, G): x = wav(f); X = Y.mel(x); V = grid(G[f.stem]); return f.parts[-3], X, V, f
def data(P, most):
    G = {p.stem: p for p in (D5 / "align/files").rglob("*.TextGrid")}; r = np.random.default_rng(1); A = []
    for w in P:
        F = [f for f in sorted((AU / w).rglob("*.flac")) if f.stem in G]; A += [item(F[i], G) for i in r.permutation(len(F))[:most]]
    return A
def f1of(net_, L):
    with torch.no_grad(): return [(torch.sigmoid(net_(torch.from_numpy(q[1])[None]))[0].numpy(), [a for a, _ in q[2]]) for q in L]
def load(file): z = np.load(file); m = Y.net(); m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files if k != "cut"}); return m.eval(), float(z["cut"])
def train():
    torch.manual_seed(0); torch.set_num_threads(6); rng = np.random.default_rng(0); t0 = time.time(); tr = data([p for p in PEOPLE if p not in OUT], 24); va = data(CUTP, 12); T = []
    for _, X, V, _ in tr:
        G = np.zeros((len(X), 2), np.float32); t = np.arange(len(X)) * Y.HOP / 22050
        for a, b in V: G[:, 0] = np.maximum(G[:, 0], np.exp(-.5 * ((t - a) / .012) ** 2)); G[(t >= a) & (t < b), 1] = 1
        if len(X) > 410: T.append((X, G))
    print(len(PEOPLE), "people,", len(T), "files", round(sum(len(q[0]) for q in T) / 6000, 1), "min,", sum(len(q[2]) for q in tr), "vowels", round(time.time() - t0), "s", flush=True); m = Y.net(); o = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2); best = 0; n = 400; w = np.array([len(q[0]) for q in T], float); w /= w.sum(); steps = 1500; sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps)
    for k in range(1, steps + 1):
        X, G = [], []
        for i in rng.choice(len(T), 24, p=w): a = int(rng.integers(0, len(T[i][0]) - n)); z = T[i][0][a:a + n]; X.append(np.maximum(z + rng.normal(0, .12, (1, 48)) + np.linspace(-1, 1, 48)[None] * rng.normal(0, .15), rng.uniform(-3, -.9)) + rng.normal(0, .05, z.shape)); G.append(T[i][1][a:a + n])
        m.train(); y = m(torch.from_numpy(np.array(X, np.float32))); g = torch.from_numpy(np.array(G)); l = nn.functional.binary_cross_entropy_with_logits(y[..., 0], g[..., 0], pos_weight=torch.tensor(4.)) + nn.functional.binary_cross_entropy_with_logits(y[..., 1], g[..., 1]); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step()
        if k % 250 == 0:
            m.eval(); P = f1of(m, va); c = max((*score(P, c), c) for c in np.arange(.2, .8, .05)); print(k, "F1", round(c[0], 1), "found", round(c[1], 1), "cut", round(c[2], 2), round(time.time() - t0), "s", flush=True)
            if c[0] > best: best = c[0]; np.savez(NEW, cut=c[2], **{a: b.numpy() for a, b in m.state_dict().items()})
def make(a):
    from tune_helper import better as B
    f, text, hum = a; x = wav(f); h = sound(hum)[: 10 * 22050]; out = []
    for name, file in (("old", OLD), ("new", NEW)):
        Y.FILE = Path(file); Y._NET = None
        try: w, V = B.plan(x, h, finder="net", talk=1.); q = O6 / f"{Path(f).stem}__{name}.wav"; sf.write(q, B.render(w, V[0], "old"), 22050); out.append((name, str(q), text))
        except B.CanNot as e: print(name, e, flush=True)
    return out
def check():
    import reader_data as RD, reader_labels as LB
    te = data(LASTP, 12); res = {}
    for name, file in (("old", OLD), ("new", NEW)): m, c = load(file); s = score(f1of(m, te), c); res[name] = [round(float(q), 1) for q in s]; print(name, "5 people: F1", res[name][0], "found", res[name][1], flush=True)
    K = [k for k in RD.ready("train") if LB.audio(k)]; K = [K[i] for i in np.random.default_rng(4).permutation(len(K))][24:34]; J = []; r = np.random.default_rng(2)
    for w in LASTP:
        S = {l.split(" ", 1)[0]: l.split(" ", 1)[1] for t in (AU / w).rglob("*.trans.txt") for l in t.read_text().splitlines()}; F = [f for f in sorted((AU / w).rglob("*.flac")) if 5 <= sf.info(f).duration <= 9]
        if len(F) < 2: F = sorted((AU / w).rglob("*.flac"), key=lambda f: abs(sf.info(f).duration - 8))[:2]
        for i in r.permutation(len(F))[:2]: J.append((str(F[i]), S[F[i].stem], str(LB.audio(K[len(J)]))))
    with ProcessPoolExecutor(3) as E: Z = sum(E.map(make, J), [])
    with ProcessPoolExecutor(2) as E: H = [h[1] for h in E.map(say, [z[1] for z in Z])]
    for name in ("old", "new"): v = [100 * sum(m.size for m in difflib.SequenceMatcher(None, words(z[2]), h, autojunk=False).get_matching_blocks()) / len(words(z[2])) for z, h in zip(Z, H) if z[0] == name]; res[name].append(round(float(np.mean(v)), 1)); print(name, "words", res[name][-1], len(v), [round(q) for q in v])
    (O6 / "result.json").write_text(json.dumps(res))
if __name__ == "__main__": train() if MODE == "train" else check()
