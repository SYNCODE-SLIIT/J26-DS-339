"""The one small test of the Teacher (rule in PLAN.md, written before). python tools/teacher_small.py FOLD   then   python tools/teacher_small.py all
A small network looks at both tries note by note and picks the meant semitone. Compared on the same notes with the plain average. Left out: one person and one sixth of the songs.
two = sees both tries; mean = sees only their average (is a learned reader alone enough?); twice = the two-try network given the first try twice (must not help)."""
import collections, json, pickle, sys
import numpy as np, torch
from torch import nn
from bpdr_sts.full_speed import full_speed; full_speed()
import reader_data as RD, train_key as TK
from bpdr_sts.note_repair import PROFILES, decode_notes
from pilot_takes_parts import line_up, bad
OUT = RD.R / "results/reader/teacher_small"; CAND = np.arange(-3, 4)
f3 = lambda n: (np.array([x["cents"] for x in n]) / 100, np.array([x["on"] for x in n]), np.array([x["off"] - x["on"] for x in n]))

def prepare(A, na, nb):
    """one sample: features notes x candidates x F, the average's choice, the true choice"""
    a, oa, da = f3(na)
    if nb is None: b2, has = a.copy(), np.ones(len(a))                 # one try only
    else:
        b, ob, db = f3(nb); io = lambda o, d: np.maximum(.05, np.r_[np.diff(o), d[-1]]); best = min(((*line_up(a - np.median(a), b - np.median(b) + s, io(oa, da), io(ob, db))[::-1],) for s in np.arange(-6, 6.1, .5)), key=lambda q: q[0])
        if len(best[1]) < 6: return None
        i, j = np.array(best[1]).T; b2 = a.copy(); b2[i] = b[j] - np.median(b[j] - a[i]); has = np.zeros(len(a)); has[i] = 1;
    mix = (a + b2) / 2; d = decode_notes(100 * mix, da, onsets_s=oa); y0 = d["semitones"].astype(int); tau = d["tuning_cents"] / 100
    T = A["T"]; q = np.abs(T[:, 0][:, None] - oa[None]).argmin(1); ok = np.abs(T[:, 0] - oa[q]) < .1
    if ok.sum() < 6: return None
    e = y0[q[ok]] + 69 - T[ok, 2]; sh = collections.Counter(np.round(e).astype(int)).most_common(1)[0][0]; y = np.full(len(a), 99); y[q[ok]] = T[ok, 2].astype(int) + sh - 69 - y0[q[ok]]; c = y0[:, None] + CAND[None]; pr = np.log(PROFILES[d["key_mode"]][(c + 69 - d["key_pc"]) % 12])
    def feats(u, v): 
        lo, hi = np.r_[0, np.diff(y0)], np.r_[np.diff(y0), 0]; w = np.abs(u - v); one = lambda z: np.repeat(z[:, None], 7, 1); m = (u + v) / 2
        return np.stack([m[:, None] - tau - c, np.abs(m[:, None] - tau - c), np.minimum(np.abs(u[:, None] - tau - c), np.abs(v[:, None] - tau - c)), np.maximum(np.abs(u[:, None] - tau - c), np.abs(v[:, None] - tau - c)), u[:, None] - tau - c, v[:, None] - tau - c, pr, one(w), one(np.log(np.maximum(da, .05))), (lo[:, None] + CAND) / 6, (hi[:, None] - CAND) / 6, one(has), one((y0 - np.median(y0)) / 6), np.repeat((CAND == 0)[None], len(a), 0), one(d["margin"].clip(0, 8) / 8)], 2).astype(np.float32)
    return dict(two=feats(a, b2), mean=feats(mix, mix), twice=feats(a, a), y=y, k=A["k"])

class Net(nn.Module):
    def __init__(self, F=15, d=32): super().__init__(); self.a = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, d), nn.GELU()); self.g = nn.GRU(7 * d, d, batch_first=True, bidirectional=True); self.o = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(.2), nn.Linear(d, 1))
    def forward(self, x): h = self.a(x); g = self.g(h.flatten(2))[0]; return self.o(torch.cat([h, g[:, :, None].expand(-1, -1, 7, -1)], 3))[..., 0] + 2.5 * x[..., 13]      # starts from the average's choice

def samples():
    p = OUT / "samples.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    R = {r["k"]: r for r in TK.prepare()}; g = collections.defaultdict(list); S = {"real": [], "bad": [], "more": []}
    for k in R: g[tuple(k.split("_")[:3])].append(k)
    for ks in g.values():
        if len(ks) > 1:
            for a, b in (sorted(ks)[:2], sorted(ks)[1::-1]): S["real"].append(prepare(R[a], R[a]["notes"], R[b]["notes"])); S["bad"].append(prepare(R[a], bad(R[a], 1), bad(R[b], 2)))
        else: r = R[ks[0]]; S["more"].append(prepare(r, bad(r, 1), bad(r, 2)))
    S = {k: [q for q in v if q] for k, v in S.items()}; OUT.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(S)); return S

def fold(f):
    torch.set_num_threads(2); S = samples(); dev = RD.songs("dev"); w = RD.WHO[f]; so = lambda q: q["k"].split("_")[1]; held = lambda q: int(so(q)) % 6 == f or so(q) in dev; tr = {n: [q for q in v if q["k"][:3] != w and not held(q)] for n, v in S.items()}; out = []
    for see in ("two", "mean"):
        P = []
        for seed in range(3):
            torch.manual_seed(seed); rng = np.random.default_rng([f, seed]); M = Net(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, 900, pct_start=.1)
            for _ in range(900):
                Q = [tr[n][rng.integers(len(tr[n]))] for n in ["real"] * 10 + ["bad"] * 3 + ["more"] * 3]; n = max(len(q["y"]) for q in Q); X = np.zeros((16, n, 7, 15), np.float32); Y = np.full((16, n), -1)
                for i, q in enumerate(Q): X[i, :len(q["y"])] = q[see]; Y[i, :len(q["y"])] = np.where(np.abs(q["y"]) <= 3, q["y"] + 3, -1)
                loss = nn.functional.cross_entropy(M(torch.from_numpy(X)).flatten(0, 1), torch.from_numpy(Y).flatten(), ignore_index=-1); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            M.eval(); P.append(M)
        with torch.no_grad():
            for kind in ("real", "bad"):
                for q in S[kind]:
                    if q["k"][:3] == w and held(q):
                        for name, x in ((see, q[see]),) + ((("twice", q["twice"]),) if see == "two" else ()): z = np.mean([torch.softmax(M(torch.from_numpy(x)[None])[0], 1).numpy() for M in P], 0); out.append(dict(k=q["k"], kind=kind, name=name, y=q["y"], pick=z.argmax(1) - 3, sure=z.max(1)))
    (OUT / f"fold_{f}.pkl").write_bytes(pickle.dumps(out)); print(w, "done", len(out), flush=True)

def right(y, pick):
    m = y != 99; e = pick[m] - y[m]; s = collections.Counter(e).most_common(1)[0][0]; return (e == s).mean()

if __name__ == "__main__":
    if sys.argv[1] == "prepare": print({k: len(v) for k, v in samples().items()})
    elif sys.argv[1] != "all": fold(int(sys.argv[1]))
    else:
        O = [o for f in range(6) for o in pickle.loads((OUT / f"fold_{f}.pkl").read_bytes())]; res = {}; rng = np.random.default_rng(0)
        for kind in ("real", "bad"):
            D = {n: {o["k"]: o for o in O if o["kind"] == kind and o["name"] == n} for n in ("two", "mean", "twice")}; ks = sorted(D["two"]); so = np.array([k.split("_")[1] for k in ks]); u = np.unique(so); i = rng.integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); V = {n: np.array([right(D[n][k]["y"], D[n][k]["pick"]) for k in ks]) for n in D}; V["average"] = np.array([right(D["two"][k]["y"], 0 * D["two"][k]["y"]) for k in ks])
            def ci(d): return (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[i].sum(1) / C[i].sum(1), [2.5, 97.5])]).round(1).tolist()
            res[kind] = dict(tries=len(ks), songs=len(u), right={n: round(100 * float(v.mean()), 1) for n, v in V.items()}, two_minus_average=ci(V["two"] - V["average"]), two_minus_mean=ci(V["two"] - V["mean"])); print(kind, res[kind])
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
