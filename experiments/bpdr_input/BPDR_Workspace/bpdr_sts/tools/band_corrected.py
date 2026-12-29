"""Control 2: same songs and bands, singing corrected. python tools/band_corrected.py prepare PART OF | train SEED.. | all"""
import sys, pickle
import numpy as np, torch, soundfile as sf
import band_pilot as BP, band_written as BW
from band_pilot import O, D, ST, WI, Band
def prepare(part, of, semi=False):
    from scipy.ndimage import median_filter; from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    L = {r["k"]: r for p in sorted(O.glob("band_?.pkl")) for r in pickle.loads(p.read_bytes())}; res = []
    for p in sorted(D.glob("*.wav"))[part::of]:
        r = L[p.stem]; x, sr = sf.read(p, dtype="float32"); y, _ = pre(x[:, 1], sr); t, f, v = F(y, sr)[:3]; v = np.asarray(v, bool) & (np.nan_to_num(f) > 0); m = np.where(v, 69 + 12 * np.log2(np.where(v, f, 440.) / 440), 0.); u = np.angle(np.exp(2j * np.pi * m[v]).mean()) / 2 / np.pi; g = r["Y"][r["ok"]].mean(0); k = max(range(12), key=lambda q: g[[(q + s) % 12 for s in (0, 2, 4, 5, 7, 9, 11)]].sum()); S = np.array([n for n in range(24, 100) if semi or (n - k) % 12 in (0, 2, 4, 5, 7, 9, 11)]); z = median_filter(m - u, 15); z = S[np.abs(z[:, None] - S[None]).argmin(1)].astype(float); X = BP.voice(t, 440 * 2 ** ((z - 69) / 12), v, len(x) / sr, 0.); res.append(dict(r, X=X, moved=float(np.mean(np.abs(z - (m - u))[v]))))
    (O / f"{'semitone' if semi else 'corrected'}_{part}.pkl").write_bytes(pickle.dumps(res)); print(part, len(res), "mean move, semitones", round(float(np.mean([r["moved"] for r in res])), 2), flush=True)
def train(seed, steps=500, kind="corrected"):
    torch.set_num_threads(3); torch.manual_seed(seed); L = sorted((r for p in sorted(O.glob(f"{kind}_?.pkl")) for r in pickle.loads(p.read_bytes())), key=lambda r: r["k"]); assert len(L) == 110; rng = np.random.default_rng(seed); M = Band(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, steps, pct_start=.1)
    for s in range(steps):
        Q, a = [], []
        for i in rng.choice(len(L), 12): Q.append(L[i]); a.append(rng.integers(0, max(1, len(L[i]["X"]) - WI)))
        A, B, K = (torch.from_numpy(np.stack([r[z][i:i + WI] for r, i in zip(Q, a)])) for z in ("X", "Y", "ok")); l = -((B * torch.log_softmax(M(A), 2)).sum(2) * K).sum() / K.sum(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
    torch.save(M.state_dict(), O / f"writtenmodel_{kind}_{seed}.pt"); print(kind, seed, round(l.item(), 3), flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prepare": prepare(int(a[1]), int(a[2]))
    elif a[0] == "prepare_semi": prepare(int(a[1]), int(a[2]), True)
    elif a[0] == "train_semi": [train(int(s), kind="semitone") for s in a[1:]]
    elif a[0] == "train": [train(int(s)) for s in a[1:]]
    else: BW.ARMS = ("corrected", "semitone") if a[0] == "all2" else ("corrected",); BW.report()
