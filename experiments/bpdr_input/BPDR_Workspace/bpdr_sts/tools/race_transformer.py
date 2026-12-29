"""Methods B and C. B = BPDR Rule 1: two REAL readings of the same sound (finder edges, rules edges) must give the same meant note. C1 = the same two readings, no rule. C2 = no edges at all.
python tools/race_transformer.py train ARM SEED. Trains on HumTrans training songs only (written tunes); no made-up mistakes; no Tararira."""
import sys, pickle
from pathlib import Path
import bpdr_gate2 as G
from bpdr_gate2 import *
from bpdr_sts.hum_tune import hum_notes
RACE = RD.R / "results/race"; ARMS = ("bpdr_rule1", "both_readings", "no_edges"); STEPS = int(__import__("os").environ.get("RACE_STEPS", 700))

def data():
    """hums with written tunes and two readings of their edges"""
    p = RACE / "humtrans_two_readings.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    dev = RD.songs("dev"); L = []
    for r in TK.prepare():
        if r["k"].split("_")[1] in dev: continue
        z = load(r["k"]); N = hum_notes(z["t"], z["f"], z["v"], z["e"])
        if len(N) >= 5 and len(r["notes"]) >= 5: L.append(dict(k=r["k"], z=z, move=r["move"], A=([n["on"] for n in r["notes"]], [n["off"] for n in r["notes"]]), B=([n["on"] for n in N], [n["off"] for n in N])))
    p.write_bytes(pickle.dumps(L)); return L

def view(r, which, rng, shift): return sample(dict(z=r["z"], on=r[which][0], off=r[which][1], move=r["move"]), "real", "normal", rng, shift)
def hide(X, arm): return torch.cat([X[..., :4], torch.zeros_like(X[..., 4:])], 2) if arm == "no_edges" else X
def fit(arm, L, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); M = Net(); opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, STEPS, pct_start=.15); kl = lambda p, q: (p * ((p + 1e-6).log() - (q + 1e-6).log())).sum(-1)
    for n in range(STEPS):
        I = rng.integers(0, len(L), 8); H = rng.uniform(-6, 6, 8); a, b = (stack([view(L[i], w, rng, h) for i, h in zip(I, H)]) for w in "AB"); la, lb = (M(hide(q[0], arm), q[1], q[3]) for q in (a, b)); loss = .5 * sum(nn.functional.cross_entropy(l.flatten(0, 1), q[2].flatten(), ignore_index=-1) for l, q in ((la, a), (lb, b)))
        if arm == "bpdr_rule1" and n >= 150: v = (a[0][..., 1] > 0) & ~a[3]; qa, qb = la.softmax(2), lb.softmax(2); loss = loss + .5 * (kl(qa, qb) + kl(qb, qa))[v].mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
        if n % 200 == 199: print(arm, seed, n + 1, round(loss.item(), 3), flush=True)
    return M.eval()

if __name__ == "__main__":
    torch.set_num_threads(3); L = data(); print("hums", len(L), "notes a hum: finder", round(np.mean([len(r["A"][0]) for r in L]), 1), "rules", round(np.mean([len(r["B"][0]) for r in L]), 1), flush=True)
    for arm in (ARMS if sys.argv[2] == "all" else [sys.argv[2]]):
        f = RACE / f"tf_{arm}_{sys.argv[3]}.pt"
        if not f.is_file(): torch.save(fit(arm, L, int(sys.argv[3])).state_dict(), f)
