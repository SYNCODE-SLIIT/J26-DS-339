"""ONE VOICE: one listener for notes, key, beat, kind of voice (and the band). python tools/one_voice.py prepare PART OF | hums | train ARM SEED STEPS | test NAME | all
ARM: plain, bpdr, band, both. SEED 1..3. NAME: separate_1 or plain_1 ..."""
import json, pickle, sys, time
import numpy as np, torch, soundfile as sf, torch.nn.functional as F
from torch import nn
from race_key import *
import race_finder as RF, train_reader as TR, train_key as TK, train_beat as TB, band_pilot as BP
from bpdr_sts import key_judge as K, beat_judge as B
O = OUT / "one_voice"; O.mkdir(exist_ok=True); NUS = RD.R / "datasets/nus48e/nus-smc-corpus_48"; MAXN = 120
class OneVoice(nn.Module):
    def __init__(self):
        super().__init__(); self.ear = H.HumReader(); self.key = K.KeyJudge(); self.beat = B.BeatJudge(); self.sk = nn.Linear(192, 48, bias=False); self.sb = nn.Linear(192, 48, bias=False); self.kind = nn.Sequential(nn.Linear(384, 32), nn.GELU(), nn.Dropout(.2), nn.Linear(32, 3)); self.band = nn.Sequential(nn.Dropout(.2), nn.Linear(96, 1)); nn.init.zeros_(self.sk.weight); nn.init.zeros_(self.sb.weight)
    def listen(self, x): return self.ear.gru(self.ear.front(x.transpose(1, 2)).transpose(1, 2))[0]
    def forward(self, x): return self.ear.out(self.listen(x))
    def on_notes(self, h, N):
        """what was heard during each note"""
        out = h.new_zeros(len(N), max(len(n) for n in N), 192)
        for i, n in enumerate(N):
            c = torch.cat([h.new_zeros(1, 192), h[i].cumsum(0)]); a = torch.tensor([min(int(q["on"] / .02), len(h[i]) - 1) for q in n]); b = torch.maximum(torch.tensor([min(int(q["off"] / .02), len(h[i])) for q in n]), a + 1); out[i, :len(n)] = (c[b] - c[a]) / (b - a)[:, None]
        return out
    def keys(self, V, there, s=None):
        """24 key scores, and for each note the scores of the 12 notes the band may play"""
        t, o, n, f = V.shape; z = self.key.inp(V.reshape(t * o, n, f)); z = z if s is None else z + self.sk(s)[:, None].expand(t, o, n, 48).reshape(t * o, n, 48); h = self.key.gru(z)[0]; k = there[:, None].expand(t, o, n).reshape(t * o, n, 1); y = self.key.out(torch.cat([(h * k).sum(1) / k.sum(1), h.masked_fill(k == 0, -9).max(1).values], 1)).reshape(t, o); return y, self.band(h).reshape(t, o, n)[:, :12].transpose(1, 2)
    def beats(self, X, G, there, s=None):
        t, o, n, f = X.shape; z = self.beat.inp(X.reshape(t * o, n, f)); z = z if s is None else z + self.sb(s)[:, None].expand(t, o, n, 48).reshape(t * o, n, 48); h = self.beat.gru(z)[0]; k = there[:, None].expand(t, o, n).reshape(t * o, n, 1); return self.beat.out(torch.cat([(h * k).sum(1) / k.sum(1), h.masked_fill(k == 0, -9).max(1).values, G.reshape(t * o, -1)], 1)).reshape(t, o)
    def kinds(self, h): return self.kind(torch.cat([h.mean(1), h.std(1)], 1))
def start(seed):
    R = A.load(); M = OneVoice(); M.ear.load_state_dict(torch.load(OUT / f"finder_{seed}.pt", weights_only=True)["state"]); M.key.load_state_dict(R.keys[(seed - 1) % len(R.keys)].state_dict()); M.beat.load_state_dict(R.beats[(seed - 1) % len(R.beats)].state_dict()); return M
def sound(xs): n = max(len(x) for x in xs) // 2 * 2; X = np.zeros((len(xs), n, H.BANDS + 5), np.float32); [X.__setitem__((i, slice(0, len(x))), x) for i, x in enumerate(xs)]; return torch.from_numpy(X)
# ------------------------------------------------ data
def piece(tmp, x, sr):
    sf.write(tmp, x, sr, subtype="FLOAT"); y, _, t, f, v = S._load_voice(tmp, "sing"); X = H.features(y, sr, t, f, v); return dict(x=X[:len(X) // 2 * 2].astype(np.float16), t=t, f=f, v=np.asarray(v, bool), e=frame_energy_db(y, sr, t))
def prepare(part, of):
    torch.set_num_threads(2); L, g = BP.load(); FO = BP.folds(L, g); held = set(FO[0][0]) | set(FO[1][0]); bad = {g[i] for i in held}; Ms = []; tmp = O / f"tmp_{part}.wav"; out = []
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    J = [("mir", i, a) for i in range(len(L)) for a in range(3)] + [("read", i, a) for i in sorted(held) for a in range(2)] + [("nus", str(p), a) for p in sorted(NUS.glob("*/*/*.wav")) for a in range(3)]
    for kind, i, a in J[part::of]:
        p = i if kind == "nus" else (BP.D if kind == "mir" else BP.D.parent / "LyricsWav") / f"{L[i]['k']}{'' if kind == 'mir' else '_lyrics'}.wav"; m = sf.info(p); T = 20 if kind == "mir" else 9; end = m.duration - T
        if end <= 0 and a: continue
        s = max(0, end * (a / 2 if kind == "mir" else (a + 1) / 4)); x, sr = sf.read(p, start=int(s * m.samplerate), frames=int(T * m.samplerate), dtype="float32"); x = x if x.ndim == 1 else x[:, 1] if kind == "mir" else x.mean(1)
        try: r = piece(tmp, x, sr)
        except ValueError: continue
        if kind == "nus": from pathlib import Path; out.append(dict(kind=0 if Path(i).parent.name == "read" else 2, use="train", who=Path(i).parent.parent.name, x=r["x"])); continue
        if kind == "read": out.append(dict(kind=0, use="test", who=L[i]["who"], x=r["x"])); continue
        N = [q for q in [RF.notes(M, r, c) for M, c in Ms] + [hum_notes(r["t"], r["f"], r["v"], r["e"])] if len(q) >= 5]
        if not N: continue
        q = L[i]; c = np.array([np.corrcoef(np.roll(KS[z == "minor"], k), q["Y"][q["ok"]].mean(0))[0, 1] for k, z in KJ.KEYS]); use = "test" if i in held else "no" if g[i] in bad else "train"; Y = []
        for n in N:       # the band during each note, in the frame of the singer's own tuning; the chances below use the same frame
            Z = []
            for w in n: j = slice(int((s + w["on"]) / BP.ST), max(int((s + w["on"]) / BP.ST) + 1, int(np.ceil((s + w["off"]) / BP.ST)))); z = q["Y"][j][q["ok"][j]]; Z.append(z.mean(0) if len(z) else np.zeros(12))
            Y.append(np.array(Z, np.float32))
        out.append(dict(r, kind=2, use=use, band=True, who=q["who"], g=int(g[i]), N=N, Y=Y, true=int(RM[c.argmax()])))
    tmp.unlink(missing_ok=True); (O / f"voice_{part}.pkl").write_bytes(pickle.dumps(out)); print(part, len(out), flush=True)
RM = np.array([(k + 3 * (m == "minor")) % 12 for k, m in KJ.KEYS])
def hums():
    FR = pickle.loads((OUT / "ideas/five_readings.pkl").read_bytes()); RB = {r["k"]: r for r in pickle.loads((TB.OUT / "tunes.pkl").read_bytes())}; dev = RD.songs("dev"); tr = RD.songs("train"); L = []
    for r in TK.prepare():
        k = r["k"]; s = k.split("_")[1]; b = RB.get(k)
        if s in dev or s not in tr or k not in FR or b is None: continue
        z = np.load(RD.OUT / f"{k}.npz"); L.append(dict(k=k, x=z["x"][:len(z["x"]) // 2 * 2], N=[n[:MAXN] for n in FR[k]], y=TK.label(r).astype(np.float32), at=r["T"][:, 0], tb=b["tb"], metre=b["metre"]))
    (O / "hums.pkl").write_bytes(pickle.dumps(L)); print("hums", len(L))
def small_hums():
    """the training hums with their sound left on the disk, to save memory"""
    p, q = O / "hums_x.npy", O / "hums_rest.pkl"
    if not q.is_file(): L = pickle.loads((O / "hums.pkl").read_bytes()); np.save(p, np.concatenate([r["x"] for r in L]).astype(np.float16)); e = np.cumsum([0] + [len(r["x"]) for r in L]); [r.update(x=(int(i), int(j))) for r, i, j in zip(L, e, e[1:])]; q.write_bytes(pickle.dumps(L))
    X = np.load(p, mmap_mode="r"); L = pickle.loads(q.read_bytes()); [r.update(x=X[r["x"][0]:r["x"][1]]) for r in L]; return L
def memory_short(least=1.6):
    import psutil
    return psutil.virtual_memory().available / 2 ** 30 < least
def pads(N): n = max(len(q) for q in N); W_ = np.zeros((len(N), n), np.float32); [W_.__setitem__((i, slice(0, len(q))), 1) for i, q in enumerate(N)]; return torch.from_numpy(W_)
def kv(N): n = max(len(q) for q in N); V = np.zeros((len(N), 24, n, K.NOTE_IN), np.float32); [V.__setitem__((i, slice(None), slice(0, len(q))), K.views(q)) for i, q in enumerate(N)]; return torch.from_numpy(V)
def train(arm, seed, steps):
    full_speed(); torch.set_num_threads(4); torch.manual_seed(seed); rng = np.random.default_rng([seed, 24]); bp, bn = arm in ("bpdr", "both"), arm in ("band", "both"); M = start(seed); Q = small_hums(); VO = [r for p in sorted(O.glob("voice_?.pkl")) for r in pickle.loads(p.read_bytes()) if r["use"] == "train"]; MI = [r for r in VO if r.get("band")]; KD = [[r["x"] for r in VO if r["kind"] == 0], [r["x"] for r in Q], [r["x"] for r in VO if r["kind"] == 2 and not r.get("band")]]; ks = RD.ready("train"); hum = [TR.load(k) for k in np.random.default_rng(seed).choice(ks, 400, False)]; sc = [RF.clip(n, ph) for n in RF.SING for ph in (False, True)]; SG = [dict(x=r["x"], y=y) for r in sc for y in r["ys"]]; _, _, W1, W2 = pickle.loads((TB.OUT / "small_6.pkl").read_bytes()); WT = W1 * 2 + W2
    new = [p for n, p in M.named_parameters() if n.split(".")[0] in ("sk", "sb", "kind", "band")]; old = [p for n, p in M.named_parameters() if n.split(".")[0] not in ("sk", "sb", "kind", "band")]; opt = torch.optim.AdamW([dict(params=old, lr=2e-4), dict(params=new, lr=1e-3)], weight_decay=.03); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [4e-4, 2e-3], steps, pct_start=.1); w = torch.tensor([4., 1.]); log = np.zeros(6); t0 = time.time(); ce = lambda y, z: -(y * torch.log_softmax(z, 1)).sum(1).mean()
    print(arm, seed, "hums", len(Q), "band pieces", len(MI), "speech", len(KD[0]), "sung", len(KD[2]), flush=True)
    CK = O / f"half_{arm}_{seed}.pt"; begin = 0
    if CK.is_file(): c = torch.load(CK, weights_only=False); M.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); sch.load_state_dict(c["s"]); rng.bit_generator.state = c["r"]; torch.set_rng_state(c["t"]); begin = c["n"]; log = c["log"]; print("goes on from step", begin, flush=True)
    for n in range(begin + 1, steps + 1):
        M.train(); [m.eval() for m in M.ear.modules() if isinstance(m, nn.BatchNorm1d)]; opt.zero_grad(); ls = np.zeros(6)
        a, b = TR.batch(hum, rng, size=4), TR.batch(SG, rng, size=6); X, Y, C = (torch.cat(q) for q in zip(a, b)); z = M(X); l = F.binary_cross_entropy_with_logits(z, Y, reduction="none") * (1 + (w - 1) * (Y > .3)); l = (l.sum(-1) * C).sum() / C.sum(); l.backward(); ls[0] = l.item()
        U = [Q[i] for i in rng.integers(0, len(Q), 4)]; h = M.listen(sound([r["x"] for r in U])); two = [rng.choice(len(r["N"]), 2, False) for r in U]; y = torch.from_numpy(np.stack([r["y"] for r in U])); P = []; l = 0.
        for j in (0, 1): N = [r["N"][q[j]] for r, q in zip(U, two)]; k, _ = M.keys(kv(N), pads(N), M.on_notes(h, N)); l = l + .5 * ce(y, k); P.append(torch.log_softmax(k, 1))
        ls[1] = float(l); rule = ((P[0].exp() - P[1].exp()) * (P[0] - P[1])).sum(1).mean(); ls[4] = rule.item(); l = l + .5 * rule * bp; N = [r["N"][q[0]] for r, q in zip(U, two)]; so = M.on_notes(h, N); bl = []
        for i, (r, q) in enumerate(zip(U, N)):
            if r["metre"] == 3: continue
            X, G, A_ = B.views(q); g = np.array([B.agree(r["at"], r["tb"], *a) for a in A_])
            if g.max() < .7: continue
            g = (g >= max(.7, g.max() - .05)).astype(np.float32); bl.append(ce(torch.from_numpy(g / g.sum())[None], M.beats(torch.from_numpy(X)[None], torch.from_numpy(G)[None], torch.ones(1, len(q)), so[i:i + 1, :len(q)])))
        if bl: l = l + torch.stack(bl).mean(); ls[2] = torch.stack(bl).mean().item()
        l.backward(); D_ = [TK.written(WT[i], rng) for i in rng.integers(0, len(WT), 4)]; N = [d["notes"][:MAXN] for d in D_]; l = .5 * ce(torch.from_numpy(np.stack([TK.label(d) for d in D_]).astype(np.float32)), M.keys(kv(N), pads(N))[0]); z = TB.written(WT[rng.integers(len(WT))], rng)
        if z: g = z["q"]; g = (g >= max(.7, g.max() - .05)).astype(np.float32); l = l + .25 * ce(torch.from_numpy(g / g.sum())[None], M.beats(torch.from_numpy(z["F"])[None], torch.from_numpy(z["G"])[None], torch.ones(1, z["F"].shape[1])))
        l.backward(); XS = []
        for c in (0, 1, 2) * 3: x = KD[c][rng.integers(len(KD[c]))]; i = 2 * int(rng.integers(0, max(1, (len(x) - 400) // 2 + 1))); XS.append(x[i:i + 400])
        l = .5 * F.cross_entropy(M.kinds(M.listen(sound(XS))), torch.tensor([0, 1, 2] * 3)); l.backward(); ls[3] = 2 * l.item(); U = [MI[i] for i in rng.integers(0, len(MI), 4)]; pick = [rng.integers(len(r["N"])) for r in U]
        if bn: N = [r["N"][i] for r, i in zip(U, pick)]; _, q = M.keys(kv(N), pads(N), M.on_notes(M.listen(sound([r["x"] for r in U])), N)); Y = torch.zeros_like(q); [Y[i].__setitem__(slice(0, len(n)), torch.from_numpy(r["Y"][p])) for i, (r, p, n) in enumerate(zip(U, pick, N))]; l = -(Y * torch.log_softmax(q, 2)).sum() / Y.sum(); l.backward(); ls[5] = l.item()
        nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); log += ls
        if n % 100 == 0: print(arm, seed, n, "notes key beat kind apart band", (log / 100).round(3).tolist(), f"{(time.time() - t0) / (n - begin):.2f} s a step", flush=True); log[:] = 0
        low = n % 5 == 0 and n < steps and memory_short()
        if n % 50 == 0 or low: torch.save(dict(m=M.state_dict(), o=opt.state_dict(), s=sch.state_dict(), r=rng.bit_generator.state, t=torch.get_rng_state(), n=n, log=log), CK.with_suffix(".tmp")); CK.with_suffix(".tmp").replace(CK)
        if low: print("memory is short: saved at step", n, "and closed", flush=True); sys.exit(75)
    M.eval(); cut = float(RF.tune_cut(M, sc)); torch.save(dict(state=M.state_dict(), cut=cut, arm=arm, seed=seed), O / f"{arm}_{seed}.pt"); CK.unlink(missing_ok=True); print("saved", arm, seed, round(cut, 2), flush=True)
# ------------------------------------------------ test
def test(name):
    torch.set_num_threads(4); arm, seed = name.rsplit("_", 1); alone = arm == "separate"; M = start(int(seed))
    if alone: cut = torch.load(OUT / f"finder_{seed}.pt", weights_only=True)["cut"]
    else: d = torch.load(O / f"{name}.pt", weights_only=True); M.load_state_dict(d["state"]); cut = d["cut"]
    M.eval(); res = {}
    @torch.no_grad()
    def judge(r, N):
        N = N[:400]; s = None if alone else M.on_notes(M.listen(sound([r["x"]])), [N]); k, bd = M.keys(kv([N]), pads([N]), s); X, G, A_ = B.views(N); p = torch.softmax(M.beats(torch.from_numpy(X)[None], torch.from_numpy(G)[None], pads([N]), s), 1)[0].numpy(); i = B.together(p, A_, np.array([n["on"] for n in N]))[0]; return int(k[0].argmax()), A_[i], bd[0].numpy()
    res["sing_starts"] = [(str(RF.who[r["n"]]), float(np.mean([RF.scores([q["on"] for q in RF.notes(M, r, cut)], T)[0] for T in r["T"]]))) for r in (RF.clip(n) for n in RF.HELD)]
    lab = {r["k"]: r for r in TK.prepare()}; RB = {r["k"]: r for r in pickle.loads((TB.OUT / "tunes.pkl").read_bytes())}; res.update(hum_notes=[], hum_key=[], hum_beat=[], lift=[], right=[], mir_key=[], band=[], kind=[])
    dv = [TR.load(k) for k in RD.ready("dev")]
    for r in dv:
        s = r["k"].split("_")[1]; N = RF.notes(M, r, cut); res["hum_notes"].append((s, float(TR.rate(r, N)[0])))
        if r["k"] in lab:       # too few notes counts as wrong, so that every version is scored on the same recordings
            k, b, _ = judge(r, N) if len(N) >= 5 else (None, None, None); res["hum_key"].append((s, float(k is not None and TK.label(lab[r["k"]])[k] > 0)))
            if r["k"] in RB and RB[r["k"]]["metre"] != 3: res["hum_beat"].append((s, float(b is not None and B.agree(lab[r["k"]]["T"][:, 0], RB[r["k"]]["tb"], *b) >= .7)))
    Hd = heard(); P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]
    for r in P:
        h = Hd[r["q"]]; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); t = t[ok]; T = np.array(r["true"], float)[ok]; WR = [np.array(q["true"], float)[ok] for q in r["decoys"]]; N = RF.notes(M, h, cut); y = np.full(len(t), np.nan)
        if len(N) >= 5:
            k, b, _ = judge(h, N)
            try: tune = read_hum(N, key_hint=KJ.KEYS[k], beat_hint=(float(b[0]), float(b[1])))["versions"]["song"]; y = hold(t, [n["on"] for n in N], [n["off"] for n in N], [int(n["midi"]) for n in tune])
            except HumError: pass
        u = float(right(y, T).mean()); res["right"].append((r["s"], u)); res["lift"].append((r["s"], u - float(np.mean([right(y, q).mean() for q in WR]))))
    VO = [r for p in sorted(O.glob("voice_?.pkl")) for r in pickle.loads(p.read_bytes()) if r["use"] == "test"]
    for r in VO:
        if not r.get("band"): continue
        N = RF.notes(M, r, cut)
        if len(N) < 5: res["mir_key"].append((str(r["g"]), 0.)); continue
        res["mir_key"].append((str(r["g"]), float(RM[judge(r, N)[0]] == r["true"]))); Y = r["Y"][0]; q = torch.softmax(torch.from_numpy(judge(r, r["N"][0])[2]), 1).numpy(); ok = Y.sum(1) > 0; res["band"].append((str(r["g"]), float(BP.cos(q[ok], Y[ok]).mean()) if ok.any() else 0.))
    KT = [(r["who"], r["kind"], r) for r in VO] + [(r["k"][:3], 1, r) for r in dv]
    if alone:
        from bpdr_sts import voice_kind as V       # the app's recogniser on the same pieces is tested in 'kinds'
        res["kind"] = json.loads((O / "kind_today.json").read_text()) if (O / "kind_today.json").is_file() else []
    else:
        with torch.no_grad():
            for wh, k, r in KT: x = r["x"]; q = [x[i:i + 400] for i in range(0, max(1, len(x) - 399), 200)]; res["kind"].append((f"{k}", float(torch.softmax(M.kinds(M.listen(sound(q))), 1).mean(0).argmax() == k)))
    (O / f"test_{name}.json").write_text(json.dumps(res)); print(name, {k: round(100 * float(np.mean([v for _, v in q])), 1) for k, q in res.items() if q}, flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]; {"hums": hums}[a[0]]() if a[0] == "hums" else prepare(int(a[1]), int(a[2])) if a[0] == "prepare" else train(a[1], int(a[2]), int(a[3])) if a[0] == "train" else [test(n) for n in a[1:]]
