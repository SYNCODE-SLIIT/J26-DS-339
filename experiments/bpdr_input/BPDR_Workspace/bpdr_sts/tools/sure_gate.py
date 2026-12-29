"""Check of the locked sound on the other half, and hums for the gate and the test (note model that never heard the person).
python tools/sure_gate.py check PART OF | hums gate|test PART OF | scorecheck"""
from sure_design import *
import reader_data as RD, torch
from bpdr_sts import hum_reader as HR
LOCK = "quiet, dip .11 of 2"; O13 = R / "results/sure_gate"; O13.mkdir(exist_ok=True); LEFT = {}
def peaks(P, N, t, f, v):
    """numbers about how sure our model is, one row for each note"""
    s = 12 * np.log2(np.where(np.asarray(v, bool) & (np.nan_to_num(f) > 0), np.nan_to_num(f), np.nan) / 440) + 69; out = []
    for i, (a, d, p) in enumerate(N):
        j = int(round(a / HR.STEP_S)); e = int(round((a + d) / HR.STEP_S)); m = (t > a + .2 * d) & (t < a + .8 * d) & np.isfinite(s); q = s[m]; same = [abs(N[k, 2] - p) for k in (i - 1, i + 1) if 0 <= k < len(N)]
        out.append([float(P[max(0, j - 2):j + 3, 0].max()), float(P[max(0, e - 3):e + 4, 0].max()), float(P[j:max(j + 1, e), 0][3:].max()) if e - j > 4 else 0., float(P[j:max(j + 1, e), 1].mean()), float(np.nanstd(q)) if len(q) > 2 else 2., .5 - abs(p - round(p)), float(d), float(len(q) / max(1, ((t > a + .2 * d) & (t < a + .8 * d)).sum())), min(same) if same else 9.])
    return out
def left(k):
    w = k[:3]
    if w not in LEFT: z = torch.load(RD.R / f"results/reader/loso/finder_{w}0.pt", weights_only=True); M = HR.HumReader(); M.load_state_dict(z["state"]); LEFT[w] = (M.eval(), z["cut"])
    return LEFT[w]
def hums(part, i, m):
    torch.set_num_threads(1); from hum_hand_over import sung
    for k in json.loads((O11 / "split.json").read_text())[part][i::m]:
        f = O13 / f"{part}_{k}.json"
        if f.is_file(): continue
        z = np.load(RD.OUT / f"{k}.npz"); M, cut = left(k)
        with torch.no_grad(): P = torch.sigmoid(M(torch.from_numpy(z["x"][: len(z["x"]) // 2 * 2].astype(np.float32))[None]))[0].numpy()
        N = HR.with_pitch(HR.to_notes(P[:, 0], P[:, 1], cut), z["t"], z["f"], z["v"], z["e"]); T = AR([[n["on"], n["off"] - n["on"], n["cents"] / 100 + 69] for n in N]); c = peaks(P, T, z["t"], z["f"], z["v"]); ok = T[:, 0] + T[:, 1] < 10; T = T[ok]; c = [q for q, o in zip(c, ok) if o]
        if len(T) < 3: f.write_text("{}"); continue
        x, sr = H._load(L.audio(k)); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); _, _, a, b = H.shape(x, T, H.next_reader); r = dict(name=k, inside=T.tolist(), sure=c, labels=[sung(k, 10)], before=a.tolist(), ours=b.tolist())
        if part == "gate": r["all"] = build2(Voice(x, H.SR), T, np.ones(len(T), bool), H.next_reader, LOCK)[1].tolist()
        f.write_text(json.dumps(r))
def check(i, m):
    torch.set_num_threads(1)
    for kind, d in jobs()[1::2][i::m]:
        f = O13 / f"check_{kind}_{d.name}.json"
        if f.is_file(): continue
        T = AR(json.loads((C / f"{kind}_{d.name}.json").read_text())["inside"]); f.write_text(json.dumps({"new sound": build2(Voice(load2(d), H.SR), T, np.ones(len(T), bool), H.next_reader, LOCK)[1].tolist()}))
def table(Z, LL, who, names):
    P = sorted(set(who)); rng = np.random.default_rng(0); F = lambda k: np.array([np.mean([f1(whole(q[k]), l) for l in ls]) for q, ls in zip(Z, LL)]); b = F("ours")
    for k in names:
        v = F(k); g = np.array([(v - b)[[w == p for w in who]].mean() for p in P]); h = w_ = 0
        for q, ls in zip(Z, LL): a, c = hit(whole(q["ours"]), ls[0]), hit(whole(q[k]), ls[0]); h += int((c & ~a).sum()); w_ += int((a & ~c).sum())
        s = np.mean([split(q[k], ls[0]) for q, ls in zip(Z, LL)], 0); print(f"  {k:12s} {v.mean():5.1f} | by person {g.mean():+5.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)} | helped {h} harmed {w_} | split {s[0]:.0f}% joined {s[1]:.0f}%")
def scorecheck():
    from better_search import held
    Q = [{**json.loads((C / p.name[6:]).read_text()), **json.loads(p.read_text())} for p in sorted(O13.glob("check_*.json"))]
    for kind in ("hum", "sung", "new singers"):
        Z = [q for q in Q if q["kind"] == ("hum" if kind == "hum" else "sung") and (kind != "new singers" or held(q["name"]))]; print(f"\n{kind} {len(Z)}"); table(Z, [[written(q["name"].rsplit("_", 0)[0], q["labels"][0])[0]] if kind == "hum" else [whole(l) for l in q["labels"][1:]] for q in Z], [q["name"][:3] if kind == "hum" else q["name"] for q in Z], ("before", "ours", "new sound", "inside"))
if __name__ == "__main__":
    a = sys.argv
    if a[1] == "check": check(int(a[2]), int(a[3]))
    elif a[1] == "hums": hums(a[2], int(a[3]), int(a[4]))
    else: scorecheck()
