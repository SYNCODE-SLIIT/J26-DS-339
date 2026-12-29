"""Train the note finder of the Hum Reader. python tools/train_reader.py LEFT_OUT_SINGER|none SEED STEPS [TAG]
Trains on training songs of the other singers, then scores the left-out singer with the rules and with the model. The cut for a start is chosen on the training singers only."""
import json, sys, time
import numpy as np, torch
import torch.nn.functional as F
import reader_data as RD
from bpdr_sts import hum_reader as H
from bpdr_sts.full_speed import full_speed
from bpdr_sts.hum_tune import HumError, hum_notes, read_hum
from check_note_finding import f1
OUT = RD.R / "results/reader"

def target(T, n):
    """start (a small bump, so 20 ms off is not fully wrong) and sounding, every 20 ms"""
    g = np.arange(n) * H.STEP_S; s = np.exp(-.5 * ((g[:, None] - T[None, :, 0]) / .015) ** 2).max(1); on = ((g[:, None] >= T[None, :, 0]) & (g[:, None] < T[None, :, 1])).any(1); return np.stack([np.where(s < .05, 0, s), on], 1).astype(np.float32)

def load(k): z = np.load(RD.OUT / f"{k}.npz"); x = z["x"]; n = len(x) // 2 * 2; return dict(k=k, x=x[:n], y=target(z["T"], n // 2), T=z["T"], t=z["t"], f=z["f"], v=z["v"], e=z["e"])

def batch(L, rng, n=800, size=16):
    X, Y = np.zeros((size, n, H.BANDS + 5), np.float32), np.zeros((size, n // 2, 2), np.float32); M = np.zeros((size, n // 2), np.float32)
    for i in range(size):
        r = L[rng.integers(len(L))]; m = len(r["x"]); a = 2 * int(rng.integers(0, max(1, (m - n) // 2 + 1))); q = r["x"][a:a + n].astype(np.float32); B = H.BANDS
        q[:, :B] = q[:, :B] + rng.normal(0, .15) + np.interp(np.arange(B), np.linspace(0, B - 1, 5), rng.normal(0, .15, 5))      # another microphone
        if rng.random() < .4: q[:, :B] = np.logaddexp(4 * q[:, :B], 4 * (rng.uniform(-2.6, -1.4) + rng.normal(0, .15, (len(q), B)))) / 4      # noise in the room
        if rng.random() < .3: b = rng.integers(0, B - 8); q[:, b:b + 8] = q[:, :B].mean()
        X[i, :len(q)] = q; Y[i, :len(q) // 2] = r["y"][a // 2:a // 2 + len(q) // 2]; M[i, :len(q) // 2] = 1
    return map(torch.from_numpy, (X, Y, M))

def run(M, L):
    M.eval(); out = []
    with torch.no_grad():
        for r in L: out.append(torch.sigmoid(M(torch.from_numpy(r["x"].astype(np.float32))[None]))[0].numpy())
    M.train(); return out

def rate(r, notes, song=True):
    """F1 with start and pitch (any octave), start only"""
    if len(notes) < 3: return [0., 0., 0.]
    on = np.array([n["on"] for n in notes]); s = f1(r["T"][:, 0], 0 * r["T"][:, 0], on, 0 * on, .05)[2]
    try: p = np.array([q["midi"] for q in read_hum(notes)["versions"]["song"]], float)
    except HumError: return [0., s, 0.]
    c = 69 + np.array([n["cents"] for n in notes]) / 100; return [f1(r["T"][:, 0], r["T"][:, 2], on, p, .05, True)[2], s, f1(r["T"][:, 0], r["T"][:, 2], on, np.round(c), .05, True)[2]]

if __name__ == "__main__":
    full_speed(); left, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); tag = sys.argv[4] if len(sys.argv) > 4 else "gate"
    torch.set_num_threads(3); torch.manual_seed(seed); rng = np.random.default_rng([seed, 21]); ks = RD.ready("train"); A = [load(k) for k in ks if k[:3] != left]; V = [load(k) for k in ks if k[:3] == left][::max(1, sum(k[:3] == left for k in ks) // 60)] + [load(k) for k in RD.ready("dev") if k[:3] == left]; cut_on = [A[i] for i in rng.permutation(len(A))[:24]]; ids = {r["k"] for r in cut_on}; A = [r for r in A if r["k"] not in ids]
    M = H.HumReader(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps, pct_start=.15); w = torch.tensor([4., 1.]); t0 = time.time(); run_loss = 0.
    print("train", len(A), "test", len(V), "size", sum(p.numel() for p in M.parameters()), flush=True)
    for n in range(1, steps + 1):
        X, Y, K = batch(A, rng); z = M(X); l = F.binary_cross_entropy_with_logits(z, Y, reduction="none") * (1 + (w - 1) * (Y > .3)); loss = (l.sum(-1) * K).sum() / K.sum(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); run_loss += loss.item()
        if n % 100 == 0: print(n, round(run_loss / 100, 4), f"{(time.time() - t0) / n:.2f} s a step", flush=True); run_loss = 0.
    P = run(M, cut_on); cuts = np.arange(.2, .75, .05); sc = [np.mean([f1(r["T"][:, 0], 0 * r["T"][:, 0], np.array([q[0] for q in H.to_notes(p[:, 0], p[:, 1], c)] or [0.]), np.zeros(max(1, len(H.to_notes(p[:, 0], p[:, 1], c)))), .05)[2] for r, p in zip(cut_on, P)]) for c in cuts]; cut = float(cuts[int(np.argmax(sc))]); (OUT / tag).mkdir(parents=True, exist_ok=True); torch.save(dict(state=M.state_dict(), cut=cut, left=left, seed=seed, recordings=len(A)), OUT / tag / f"finder_{left}{seed}.pt")
    if V:
        a = np.array([rate(r, hum_notes(r["t"], r["f"], r["v"], r["e"])) for r in V]); b = np.array([rate(r, H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), r["t"], r["f"], r["v"], r["e"])) for r, p in zip(V, run(M, V))]); new = np.array([r["k"].split("_")[1] in RD.songs("dev") for r in V]); res = dict(left=left, new_songs=dict(recordings=int(new.sum()), rules=(100 * a[new].mean(0)).round(1).tolist(), model=(100 * b[new].mean(0)).round(1).tolist()) if new.any() else None, trained_on=len(A), tested=len(V), cut=round(cut, 2), columns=["start+note", "start only", "start+nearest note"], rules=(100 * a.mean(0)).round(1).tolist(), model=(100 * b.mean(0)).round(1).tolist()); np.savez(OUT / tag / f"score_{left}{seed}.npz", rules=a, model=b, k=[r["k"] for r in V]); print(json.dumps(res))
