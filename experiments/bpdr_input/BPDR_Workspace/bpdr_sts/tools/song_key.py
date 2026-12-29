"""Test K: the Key Judge learns from separated voices of real songs. Rules in PLAN.md (LEARN FROM MORE REAL SINGING).
python tools/song_key.py check | songs PART OF | mir PART OF | train ARM(A|B|C) SEED [LIMIT] | report [LIMIT]
A = key of the full song, B = key from the voice's own notes, C = A + MIR-1K training people. Labels are relative-major classes."""
import os
from race_key import *
import race_finder as RF, train_reader as TR, train_key as TK, song_labels as SL
from bpdr_sts import one_tune_data as D
O = OUT / "song_key"; O.mkdir(exist_ok=True); OV = OUT / "one_voice"; VD = Path(__file__).resolve().parents[2] / "datasets/jamendo_voice"; RM = np.array([(k + 3 * (m == "minor")) % 12 for k, m in KJ.KEYS]); STEPS = 600
def finders():
    Ms = []
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    return Ms, float(np.mean([c for _, c in Ms]))
def read(Ms, cut, r):
    """the averaged reading first, then one reading per finder"""
    with torch.no_grad(): P = [torch.sigmoid(M(torch.from_numpy(np.asarray(r["x"], np.float32))[None]))[0].numpy() for M, _ in Ms]
    return [H.with_pitch(H.to_notes(p[:, 0], p[:, 1], c), r["t"], r["f"], r["v"], r["e"]) for p, c in [(np.mean(P, 0), cut)] + [(p, c) for p, (_, c) in zip(P, Ms)]]
def songs(part, of):
    torch.set_num_threads(2); Ms, cut = finders(); q = O / f"notes_{part}.pkl"; out = pickle.loads(q.read_bytes()) if q.is_file() else {}; t0 = time.time()
    for p in sorted(VD.glob("*.json"), key=lambda p: int(p.stem)):
        if int(p.stem) % of != part or p.stem in out: continue
        x, sr = sf.read(VD / f"{p.stem}_voice.flac", dtype="float32"); tmp = O / f"tmp_{part}.wav"; sf.write(tmp, x, sr, subtype="FLOAT")
        try: y, _, t, f, v = S._load_voice(tmp, "sing"); X = H.features(y, sr, t, f, v); out[p.stem] = read(Ms, cut, dict(x=X[:len(X) // 2 * 2], t=t, f=f, v=np.asarray(v, bool), e=frame_energy_db(y, sr, t)))
        except ValueError: out[p.stem] = []
        q.write_bytes(pickle.dumps(out))
        if time.time() - t0 > 240: break
    (O / f"tmp_{part}.wav").unlink(missing_ok=True); print(part, len(out), "songs read", flush=True)
def mir(part, of):
    torch.set_num_threads(2); Ms, cut = finders(); L = [r for i in range(4) for r in pickle.loads((OV / f"voice_{i}.pkl").read_bytes()) if r.get("band") and r["use"] == "test"][part::of]
    (O / f"mir_{part}.pkl").write_bytes(pickle.dumps([dict(who=r["who"], g=r["g"], true=r["true"], N=read(Ms, cut, r)[0]) for r in L])); print(part, len(L), flush=True)
def voices(limit=10 ** 6):
    J = {r["id"]: r for p in O.glob("labels_?.json") for r in json.loads(p.read_text())}; N = {k: v for p in O.glob("notes_?.pkl") for k, v in pickle.loads(p.read_bytes()).items()}; out = []; why = {}
    for r in SL.order():
        k = r["track_id"]
        if k not in N or k not in J: continue
        m = json.loads((VD / f"{k}.json").read_text()); j = J[k]; w = "rap" if any(q in m["tags"] for q in ("---rap", "---hiphop")) else "key not steady" if j["agree"] < 3 else "little singing" if m["sung"] < .3 or not N[k] or len(N[k][0]) < 12 else ""
        why[w or "used"] = why.get(w or "used", 0) + 1
        if w: continue
        V = [[dict(n, cents=n["cents"] - 100 * j["tuning"]) for n in q][:200] for q in N[k] if len(q) >= 8]; n = V[0]; h = np.bincount(np.round(np.array([q["cents"] for q in n]) / 100 + 69).astype(int) % 12, [min(q["off"] - q["on"], 2) for q in n], 12); out.append(dict(k=k, N=V, A=SL.cls(j["key"]), B=SL.cls(SL.key(h)[0])))
    return out[:limit], why
def loss_class(z, y): return -torch.logsumexp(torch.log_softmax(z, 1) + torch.where(torch.from_numpy(RM)[None] == y[:, None], 0., -1e9), 1)
def train(arm, seed, limit):
    torch.set_num_threads(4); torch.manual_seed(seed); rng = np.random.default_rng([339, seed]); R = A.load(); M = KJ.KeyJudge(); M.load_state_dict(R.keys[(seed - 1) % len(R.keys)].state_dict()); V, why = voices(limit); print(arm, seed, "songs used", len(V), why, "voice's own key agrees with the song's", round(100 * np.mean([v["A"] == v["B"] for v in V]), 1), flush=True)
    HU = pickle.loads((OV / "hums_rest.pkl").read_bytes()); T = D.load_tunes(); mine = {k: t for k, t in T.items() if k.split("_")[0] in set(RD.SPLIT["train"])}; held = {k: t for k, t in T.items() if k not in mine}; more, _ = D.without_copies(D.load_more(), held); W_ = list(mine.values()) * 4 + list(more.values())
    X = [dict(N=v["N"], c=v["B" if arm == "B" else "A"]) for v in V]; Y = [dict(N=r["N"], c=r["true"]) for i in range(4) for r in pickle.loads((OV / f"voice_{i}.pkl").read_bytes()) if r.get("band") and r["use"] == "train"] if arm == "C" else []
    opt = torch.optim.AdamW(M.parameters(), 5e-4, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, STEPS, pct_start=.1); t0 = time.time(); a = b = 0; M.train()
    for n in range(1, STEPS + 1):
        Q, lab = [], []
        for _ in range(8): r = HU[rng.integers(len(HU))]; N = r["N"][rng.integers(len(r["N"]))]; N = N if len(N) >= 5 else r["N"][0]; Q.append(N if rng.random() < .5 else TK.worse(N, rng, rng.uniform(0, 1.1))); lab.append(r["y"])
        for _ in range(8): r = TK.written(W_[rng.integers(len(W_))], rng); Q.append(r["notes"]); lab.append(TK.label(r))
        ys = []
        for i in range(16): Z = Y if Y and i % 2 else X; r = Z[rng.integers(len(Z))]; N = r["N"][rng.integers(len(r["N"]))]; Q.append(N if rng.random() < .5 else TK.worse(N, rng, rng.uniform(0, .8))); ys.append(r["c"])
        z = M(*TK.pack([dict(notes=q) for q in Q])); l1 = -(torch.from_numpy(np.stack(lab).astype(np.float32)) * torch.log_softmax(z[:16], 1)).sum(1).mean(); l2 = loss_class(z[16:], torch.tensor(ys)).mean(); opt.zero_grad(); (l1 + l2).backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); a += l1.item(); b += l2.item()
        if n % 200 == 0: print(n, "hums and tunes", round(a / 200, 3), "voices", round(b / 200, 3), f"{(time.time() - t0) / n:.2f} s a step", flush=True); a = b = 0
    torch.save(M.state_dict(), O / f"judge_{arm}{limit if limit < 10 ** 6 else ''}_{seed}.pt")
def report(limit):
    torch.set_num_threads(4); R = A.load(); tag = str(limit) if limit < 10 ** 6 else ""; Ms, cut = finders(); Hd = heard(); MI = [r for p in sorted(O.glob("mir_?.pkl")) for r in pickle.loads(p.read_bytes())]; lab = {r["k"]: r for r in TK.prepare()}; dv = [TR.load(k) for k in RD.ready("dev") if k in lab]; HN = [read(Ms, cut, r)[0] for r in dv]; P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; PN = [read(Ms, cut, Hd[r["q"]])[0] for r in P]; Z = {}; old = R.keys
    for arm in ("today", "A", "B", "C"):
        if arm != "today":
            L = sorted(O.glob(f"judge_{arm}{tag}_?.pt"))
            if len(L) < 3: continue
            R.keys = []
            for p in L: m = KJ.KeyJudge(); m.load_state_dict(torch.load(p, weights_only=True)); R.keys.append(m.eval())
        c = lambda N: np.array([chances(R, N)[RM == q].sum() for q in range(12)]); mk = np.array([len(r["N"]) >= 5 and int(c(r["N"]).argmax()) == r["true"] for r in MI], float); hk = np.array([len(N) >= 5 and TK.label(lab[r["k"]])[int(chances(R, N).argmax())] > 0 for r, N in zip(dv, HN)], float); li = []
        for r, N in zip(P, PN):
            t = np.array(r["t"]); s = np.array(r["sung"], float); ok = np.isfinite(s); t = t[ok]; T = np.array(r["true"], float)[ok]; y = hold(t, *play(R, N, int(chances(R, N).argmax()))) if len(N) >= 5 else np.full(len(t), np.nan); li.append(right(y, T).mean() - np.mean([right(y, np.array(w["true"], float)[ok]).mean() for w in r["decoys"]]))
        Z[arm] = dict(mir=100 * mk, hum=100 * hk, lift=100 * np.array(li))
    who = np.array([str(r["who"]) for r in MI]); ss = np.array([r["s"] for r in P]); so = np.array([r["k"].split("_")[1] for r in dv]); G_ = dict(mir=who, hum=so, lift=ss); rng = np.random.default_rng(0)
    def d(n, a, b): v = Z[a][n] - Z[b][n]; u = np.unique(G_[n]); m = np.array([v[G_[n] == q].mean() for q in u]); return np.round(np.r_[m.mean(), np.percentile(m[rng.integers(0, len(u), (4000, len(u)))].mean(1), [2.5, 97.5])], 1)
    print("differences: every person (or song) counts the same"); print("MIR-1K held-out:", len(MI), "pieces,", len(set(who)), "people | hums", len(dv), "| untrained", len(P), "recordings")
    for a, z in Z.items(): print(f"{a:6s} key class, singing with words {z['mir'].mean():.1f} | hum key {z['hum'].mean():.1f} | lift {np.mean([z['lift'][ss == s].mean() for s in np.unique(ss)]):.1f}")
    for a, b in (("A", "today"), ("C", "today"), ("B", "today"), ("A", "B")):
        if a in Z and b in Z: print(f"{a} minus {b}:", {n: d(n, a, b).tolist() for n in ("mir", "hum", "lift")})
def check():
    # a C major scale and an A minor tune must get the same class here, in the label maker and in the judge
    n = lambda M: [dict(on=i * .5, off=i * .5 + .45, cents=100. * (m - 69), db=-20.) for i, m in enumerate(M)]; C_ = [60, 64, 67, 65, 62, 59, 60, 67, 64, 60]; R = A.load(); f = lambda M: (int(RM[chances(R, n(M)).argmax()]), SL.cls(SL.key(np.bincount(np.array(M) % 12, minlength=12).astype(float))[0]))
    for s in range(12): print(s, f([m + s for m in C_]), end=" "); assert f([m + s for m in C_]) == (s, s)
    assert all(SL.cls(i) == RM[i] for i in range(24)); print("\nkey numbers agree")
if __name__ == "__main__":
    a = sys.argv; m = a[1]
    if m == "check": check()
    elif m in ("songs", "mir"): globals()[m](int(a[2]), int(a[3]))
    elif m == "train": train(a[2], int(a[3]), int(a[4]) if len(a) > 4 else 10 ** 6)
    else: report(int(a[2]) if len(a) > 2 else 10 ** 6)
