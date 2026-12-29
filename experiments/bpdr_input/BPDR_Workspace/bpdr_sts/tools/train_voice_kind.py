"""Train and test the speech / humming / singing recogniser. python tools/train_voice_kind.py

Speech and singing: NUS-48E (12 people, same words read and sung). Humming: HumTrans training songs, allowed singers only.
Test: each time one singer and all recordings of the test song are left out. Vocadito (singing with words) is never trained on.
Known weakness: humming comes from one dataset only, so part of its score may come from the microphone.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "tools")); W = R.parent; HUM = W / "bpdr_sts/results"
def one(a):
    from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre; from bpdr_sts import voice_kind as V
    p, start, kind, who, song = a; i = sf.info(p); n = int(9 * i.samplerate); s = max(0, int((i.frames - n) * start)); x, sr = sf.read(p, start=s, frames=n, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
    if len(x) < sr or np.abs(x).max() < .003: return None
    x, _ = pre(x, sr); t, f, v = F(x, sr)[:3]; T, M = V.windows(x, sr, t, f, v); return (kind, who, song, M) if len(T) else None
def fit(M, y, w):
    m, s = M.mean(0), M.std(0) + 1e-9; Z = np.c_[(M - m) / s, np.ones(len(M))]; A = np.zeros((Z.shape[1], 3)); Y = np.eye(3)[y]; w = w / w.sum(); reg = np.r_[np.ones(Z.shape[1] - 1), 0][:, None]
    for _ in range(2500):
        q = Z @ A; q = np.exp(q - q.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); A -= .5 * (Z.T @ ((q - Y) * w[:, None]) + .002 * reg * A)
    return dict(mean=m.tolist(), std=s.tolist(), w=A.tolist())
def train(L):
    n = {k: sum(l[0] == k for l in L) for k in range(3)}; return fit(np.concatenate([l[3] for l in L]), np.concatenate([[l[0]] * len(l[3]) for l in L]).astype(int), np.concatenate([[1 / n[l[0]] / len(l[3])] * len(l[3]) for l in L]))
def score(L, W_):
    from bpdr_sts import voice_kind as V
    return [(l[0], int(V.odds(l[3], W_).mean(0).argmax()), float(V.odds(l[3], W_).mean(0).max())) for l in L]
def table(S): return {n: (sum(a == k for a, _, _ in S), round(100 * float(np.mean([b == k for a, b, _ in S if a == k])), 1), np.bincount([b for a, b, _ in S if a == k], minlength=3).tolist()) for k, n in enumerate(("speech", "humming", "singing")) if any(a == k for a, _, _ in S)}
def jobs_nus(): return [(p, (i + 1) / 5, int(p.parent.name == "sing") * 2, p.parent.parent.name, p.stem) for p in sorted((R / "datasets/nus48e/nus-smc-corpus_48").glob("*/*/*.wav")) for i in range(3)]
if __name__ == "__main__":
    import note_repair_eval as E
    S = json.loads((R / "results/one_tune/split.json").read_text()); hum = [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01") and k.split("_")[1] in set(S["train"])]; hum = hum[::max(1, len(hum) // 150)]
    J = jobs_nus() + [(E.H / f"audio/{k}.wav", 0.0, 1, k[:3], "h" + k.split("_")[1]) for k in hum]; O = [(p, .3, 2, p.stem, p.stem) for p in sorted((W / "datasets/vocadito/Audio").glob("*.wav"))]
    with ProcessPoolExecutor(8) as ex: X = list(ex.map(one, J + O, chunksize=3))
    L = [x for x in X[:len(J)] if x]; Q = [x for x in X[len(J):] if x]; out = []; who = sorted({l[1] for l in L}); nus = {l[1] for l in L if l[0] != 1}
    for a in who:
        for b in sorted({l[2] for l in L if l[1] == a}) if a in nus else [None]:
            te = [l for l in L if l[1] == a and (b is None or l[2] == b)]; out += score(te, train([l for l in L if l[1] != a and l[2] not in {q[2] for q in te}]))
    full = train(L); from bpdr_sts import voice_kind as V
    V.WEIGHTS.write_text(json.dumps(full)); r = dict(left_out=table(out), vocadito=table(score(Q, full)), note="columns: clips, % right, answers as speech/humming/singing"); (R / "results/voice_kind").mkdir(exist_ok=True); (R / "results/voice_kind/left_out.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
