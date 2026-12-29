"""Train one Melody Evidence Model. python tools/train_evidence.py A|B|C SEED [STEPS]
A: humming only. B: A + read/sung recordings with plain labels. C: B + paired steps (order, and stay still). Same size, steps, seeds and number of recordings per step.
Dev songs are only written out at the end; the step to keep is chosen on training songs that were set aside."""
import itertools, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
import evidence_notes as N
from evidence_gate import fit
from bpdr_sts import evidence_data as D
from bpdr_sts.evidence_model import EvidenceModel, STEP, inputs, pooled
TRAIN, DEV = ("as_recorded", "random1", "random2", "random3", "random4"), ("as_recorded", "mild", "bad", "awful", "half_read"); PIECE = 16; GRID = list(itertools.product((0, .5, 1), (0, .5, 1)))

def pack(xs):
    n = max(-(-len(x) // STEP) for x in xs); X = np.zeros((len(xs), n * STEP, 6), np.float32); P = np.ones((len(xs), n), bool)
    for i, x in enumerate(xs): X[i, :len(x)] = x; P[i, :-(-len(x) // STEP)] = False
    return torch.from_numpy(X), torch.from_numpy(P)

def batch(L):
    X, P = pack([r["x"] for r in L]); m = max(len(r["y"]) for r in L); S = torch.zeros(len(L), m, P.shape[1]); Z = torch.zeros(len(L), m, 9); O, Y, K = (torch.zeros(len(L), m) for _ in range(3))
    for i, r in enumerate(L):
        for j, (a, b) in enumerate(zip(r["on"], r["off"])): p = int(a / .02 / STEP); q = min(P.shape[1], max(p + 1, int(np.ceil(b / .02 / STEP)))); p = min(p, q - 1); S[i, j, p:q] = 1 / (q - p)
        n = len(r["y"]); Z[i, :n] = torch.from_numpy(r["z"]); O[i, :n] = torch.from_numpy(r["o"]); Y[i, :n] = torch.from_numpy(r["y"]); K[i, :n] = torch.from_numpy(r["k"])
    return X, P, S, Z, O, Y, K

def predict(M, L):
    M.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(L), 32):
            X, P, S, Z, O, Y, K = batch(L[i:i + 32]); h, ev = M(X, P); q = torch.sigmoid(O + M.notes(h, ev, S, Z)); out += [q[j, :len(r["y"])].numpy() for j, r in enumerate(L[i:i + 32])]
    M.train(); return out

def brier(q, L): return float(np.mean(np.concatenate([(a - r["y"])[r["k"] > 0] ** 2 for a, r in zip(q, L)])))

if __name__ == "__main__":
    arm, seed = sys.argv[1], int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1200; torch.set_num_threads(3); torch.manual_seed(seed); rng = np.random.default_rng([5, seed]); T, V = N.load("train", TRAIN), N.load("dev", DEV)
    songs = np.random.default_rng(11).permutation(sorted({r["song"] for r in T})); aside = set(songs[:len(songs) // 6]); fitX = np.concatenate([r["X"][r["known"]] for r in T if r["song"] not in aside]); fitY = np.concatenate([r["right"][r["known"]] for r in T if r["song"] not in aside]).astype(float); simple = fit(fitX, fitY); m, s = fitX.mean(0), fitX.std(0) + 1e-9
    for r in T + V:                                                    # nothing is labelled after the last known note, so stop one second later
        end = r["off"][r["known"]].max() + 1; u = r["off"] <= end; n = int(end / .02); r.update({q: r[q][u] for q in ("on", "off", "X", "right", "known")}, **{q: r[q][:n] for q in "cve"})
    for r in T + V: p = np.clip(simple(r["X"]), 1e-4, 1 - 1e-4); r.update(x=inputs(r["c"], r["v"], r["e"]), z=np.clip((r["X"] - m) / s, -5, 5).astype(np.float32), o=np.log(p / (1 - p)).astype(np.float32), y=r["right"].astype(np.float32), k=r["known"].astype(np.float32))
    A, H = [r for r in T if r["song"] not in aside], [r for r in T if r["song"] in aside]; part_of = float(os.environ.get("SONG_SHARE", 1)); keep = set([q for q in songs if q not in aside][:max(1, round(part_of * (len(songs) - len(aside))))]); A = [r for r in A if r["song"] in keep]; print("songs", len(keep), "recordings", len(A)); nus = [(D.lined_up(w, p.stem), D.curves(p), D.curves(D.NUS / w / "sing" / p.name)) for g in D.GROUPS[1:] for w in g for p in sorted((D.NUS / w / "read").glob("*.wav"))]
    left = [(D.lined_up(w, p.stem), D.curves(p), D.curves(D.NUS / w / "sing" / p.name)) for w in D.GROUPS[0] for p in sorted((D.NUS / w / "read").glob("*.wav"))]
    def part(q, g, i, a, b): c = D.morph(q[1], q[2], q[0][i:i + PIECE], a, b); return inputs(c["c"], c["v"], c["e"])
    from bpdr_sts.full_speed import full_speed; full_speed()      # Windows slows down hidden programs
    M = EvidenceModel(); opt = torch.optim.AdamW(M.parameters(), 6e-4, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.2e-3, steps, pct_start=.1); best = (brier([1 / (1 + np.exp(-r["o"])) for r in H], H), 0, {k: v.clone() for k, v in M.state_dict().items()}); print("simple on set-aside songs", round(best[0], 4), "| size", sum(p.numel() for p in M.parameters()), flush=True); t0 = time.time()
    for n in range(1, steps + 1):
        X, P, S, Z, O, Y, K = batch([A[i] for i in rng.integers(0, len(A), 16)]); h, ev = M(X, P); loss = (F.binary_cross_entropy_with_logits(O + M.notes(h, ev, S, Z), Y, reduction="none") * K).sum() / K.sum()
        if arm != "A":                                                 # 27 recordings a step in both B and C
            if arm == "B":
                y = rng.integers(0, 2, 27); xs = [part(q, rng, rng.integers(0, len(q[0]) - PIECE), k, k) for q, k in ((nus[rng.integers(len(nus))], int(k)) for k in y)]
            else:
                xs = []
                for _ in range(3): q = nus[rng.integers(len(nus))]; i = rng.integers(0, len(q[0]) - PIECE); xs += [part(q, rng, i, a, b) for a, b in GRID]
            X, P = pack(xs); E = pooled(M(X, P)[1], P)
            if arm == "B": loss = loss + .3 * F.binary_cross_entropy_with_logits(E, torch.tensor(y, dtype=torch.float32)[:, None].expand(-1, 2))
            else:
                G = E.view(3, 3, 3, 2); ends = torch.cat([G[:, 0, 0], G[:, 2, 2]]); lab = torch.cat([torch.zeros(3, 2), torch.ones(3, 2)]); p, t = G[..., 0], G[..., 1]
                order = F.softplus(-3 * (p[:, 1:] - p[:, :-1])).mean() + F.softplus(-3 * (t[:, :, 1:] - t[:, :, :-1])).mean(); still = ((p[:, :, 1:] - p[:, :, :-1]) ** 2).mean() + ((t[:, 1:] - t[:, :-1]) ** 2).mean(); loss = loss + .3 * (F.binary_cross_entropy_with_logits(ends, lab) + order + still)
        opt.zero_grad(); loss.backward(); nn = torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
        if n % 100 == 0 or n == steps:
            b = brier(predict(M, H), H); print(n, "set-aside", round(b, 4), f"{(time.time() - t0) / n:.3f} s a step", flush=True)
            if b < best[0]: best = (b, n, {k: v.clone() for k, v in M.state_dict().items()})
    if len(sys.argv) > 4: sys.exit()
    M.load_state_dict(best[2]); M.eval(); g = np.random.default_rng(3); R_ = []
    with torch.no_grad():
        for q in left:
            for i in g.integers(0, len(q[0]) - PIECE, 6): X, P = pack([part(q, g, i, a, b) for a, b in GRID]); R_.append(pooled(M(X, P)[1], P).view(3, 3, 2).numpy())
    np.savez(N.OUT / f"dev_{arm}{seed}.npz", model=np.concatenate(predict(M, V)), simple=np.concatenate([1 / (1 + np.exp(-r["o"])) for r in V]), y=np.concatenate([r["y"] for r in V]), k=np.concatenate([r["k"] for r in V]), song=np.concatenate([[r["song"]] * len(r["y"]) for r in V]), scen=np.concatenate([[r["scen"]] * len(r["y"]) for r in V]), steps=np.array(R_), kept=best[1])
    torch.save(dict(state=best[2], mean=m, std=s, arm=arm, seed=seed, step=best[1]), N.OUT / f"model_{arm}{seed}.pt"); print("kept step", best[1], "done")
