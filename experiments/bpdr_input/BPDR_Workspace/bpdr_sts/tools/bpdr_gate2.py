"""Gate 2: does the same network get better with more labels? python tools/bpdr_gate2.py FOLD | all"""
import torch
from torch import nn
from bpdr_frames import *
W, STEP, LONG = 18, .05, 360      # notes 18 semitones up or down from the middle of the hum

def grid(z, shift, E):
    """frames x 6 inputs: pitch, voiced, loudness, pitch movement, note edge, time since edge; and the hummed pitch on the grid of notes"""
    t = np.arange(0, min(z["t"][-1], LONG * STEP), STEP); i = np.clip(np.searchsorted(z["t"], t), 0, len(z["t"]) - 1); v = np.asarray(z["v"], bool) & np.isfinite(z["f"]) & (np.nan_to_num(z["f"]) > 0); m = np.interp(z["t"], z["t"][v], 69 + 12 * np.log2(np.asarray(z["f"], float)[v] / 440)) + shift; m = m[i]; vv = v[i]; mid = np.round(np.median(m[vv])); p = m - mid; b = np.zeros(len(t)); on = np.array([e[0] for e in E]); b[np.clip((on / STEP).round().astype(int), 0, len(t) - 1)] = 1; j = np.searchsorted(on, t + STEP / 2, "right") - 1; age = np.where(j >= 0, t - on[np.clip(j, 0, None)], 1.); e = z["e"][i]
    return np.stack([p / 6, vv, np.clip((e - np.percentile(z["e"], 95)) / 20, -3, 1), np.clip(np.r_[0, np.diff(p)], -3, 3), b, np.clip(age, 0, 1)], 1).astype(np.float32), p.astype(np.float32), t, mid

class Net(nn.Module):
    """small Transformer; answer = chance of each note at each moment, starting near the hummed pitch"""
    def __init__(self, F=6, d=64, layers=2):
        super().__init__(); self.a = nn.Sequential(nn.Conv1d(F + 2, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2)); self.p = nn.Conv1d(d, d, 31, padding=15, groups=d); self.b = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0., "gelu", True, True), layers, enable_nested_tensor=False); self.o = nn.Sequential(nn.Dropout1d(.1), nn.Linear(d, 7)); self.w = nn.Parameter(torch.tensor(1.0)); self.register_buffer("C", torch.arange(-W, W + 1.))
    def forward(self, x, p, pad):
        r = p.round(); h = self.a(torch.cat([x, (p - r)[..., None], (r % 12)[..., None] / 6 - 1], 2).transpose(1, 2)); h = self.b((h + self.p(h)).transpose(1, 2), src_key_padding_mask=pad); s = self.o(h); c = self.C[None, None] - r[..., None]; near = c.abs() <= 3; return torch.where(near, torch.gather(s, 2, (c.clamp(-3, 3) + 3).long()) - self.w.abs() * (self.C - p[..., None]) ** 2, torch.full_like(c, -30.))

def sample(r, how, kind, rng, shift=0.):
    z = r["z"]; T = z["T"]; x, p, t, mid = grid(z, shift + spread(T, z["t"], mistakes(T, how, rng)) / 100, edges(r["on"], r["off"], kind, rng)); i = np.searchsorted(T[:, 0], t, "right") - 1; ok = (i >= 0) & (t < T[np.clip(i, 0, None), 1]); y = np.where(ok, np.round(T[np.clip(i, 0, None), 2] + r["move"] + shift) - mid + W, -1); y[(y < 0) | (y > 2 * W)] = -1; return x, p, y.astype(int), t, mid

def stack(Q):
    n = max(len(q[0]) for q in Q); X = np.zeros((len(Q), n, 6), np.float32); P = np.zeros((len(Q), n), np.float32); Y = np.full((len(Q), n), -1); D = np.ones((len(Q), n), bool)
    for i, q in enumerate(Q): k = len(q[0]); X[i, :k], P[i, :k], Y[i, :k], D[i, :k] = q[0], q[1], q[2], False
    return torch.from_numpy(X), torch.from_numpy(P), torch.from_numpy(Y), torch.from_numpy(D)

def test(M, Q):
    out = []
    with torch.no_grad():
        for r in Q:
            for how in ("real", "bad"):
                for kind in KINDS: s = sample(r, how, kind, rng_of(r["k"], how, kind)); X, P, _, D = stack([s]); m = M(X, P, D)[0].argmax(1).numpy() - W + s[4]; out.append(dict(k=r["k"], how=how, kind=kind, right=right(r["z"]["T"], s[3], np.where(s[0][:, 1] > 0, m, np.nan)), plain=right(r["z"]["T"], s[3], np.where(s[0][:, 1] > 0, np.round(s[1]) + s[4], np.nan))))
    return out

def parts(f):
    dev = RD.songs("dev"); w = RD.WHO[f]; R = TK.prepare(); song = lambda r: r["k"].split("_")[1]; held = lambda r: int(song(r)) % 6 == f or song(r) in dev; new = lambda r: dict(k=r["k"], z=load(r["k"]), on=[n["on"] for n in r["notes"]], off=[n["off"] for n in r["notes"]], move=r["move"]); tr = [r for r in R if r["k"][:3] != w and not held(r)]; tr = [tr[i] for i in rng_of("order", f).permutation(len(tr))]; te = [r for r in R if r["k"][:3] == w and held(r)][:60]; return [new(r) for r in tr], [new(r) for r in te]

def train(L, seed, steps=700, natural=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); M = Net(); opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps, pct_start=.15)
    for _ in range(steps): X, P, Y, D = stack([sample(L[rng.integers(len(L))], "real" if natural else rng.uniform(0, 1.1), "normal" if natural else KINDS[rng.integers(4)], rng, rng.uniform(-6, 6)) for _ in range(12)]); loss = nn.functional.cross_entropy(M(X, P, D).flatten(0, 1), Y.flatten(), ignore_index=-1); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
    return M.eval()

if __name__ == "__main__":
    torch.set_num_threads(2); OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] != "all":
        f = int(sys.argv[1]); L, Q = parts(f); O = []
        for share in (.05, .2, 1.): n = max(8, int(share * len(L))); O += [dict(o, share=share, n=n) for o in test(train(L[:n], f), Q)]; print(RD.WHO[f], share, n, round(100 * np.mean([o["right"] for o in O if o["share"] == share and o["how"] == "bad"]), 1), flush=True)
        (OUT / f"gate2_{f}.json").write_text(json.dumps(O))
    else:
        O = [o for p in OUT.glob("gate2_?.json") for o in json.loads(p.read_text())]; res = {}
        for how in ("real", "bad"):
            res[how] = {str(s): {k: round(100 * float(np.mean([o["right"] for o in O if o["share"] == s and o["how"] == how and o["kind"] == k])), 1) for k in KINDS} for s in (.05, .2, 1.)}; res[how]["just rounding"] = round(100 * float(np.mean([o["plain"] for o in O if o["how"] == how])), 1); a, b = ({(o["k"], o["kind"]): o["right"] for o in O if o["share"] == s and o["how"] == how} for s in (.05, 1.)); d = np.array([b[k] - a[k] for k in a]); so = np.array([k[0].split("_")[1] for k in a]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); res[how]["100 minus 5"] = (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])]).round(1).tolist(); print(how, json.dumps(res[how]))
        (OUT / "gate2.json").write_text(json.dumps(res, indent=1))
