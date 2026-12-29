"""The one final test. python tools/race_final.py ruler|score build|closed ; declare
closed works only after 'declare' and only while no result exists."""
import hashlib, zipfile, io
from race_key import *
from race_truth import contour
FIN = OUT / "final"; DEC = Path(__file__).resolve().parents[1] / "declarations/race_final_2026-12-23.json"; RESULT = FIN / "closed_result.json"
USED = FIN / "used_files.json"   # every project file loaded in the rehearsal, plus weights and data
ROOT = Path(__file__).resolve().parents[1]; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def used():
    A_ = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}; A_ = {p for p in A_ if W in p.parents and ".venv" not in p.parts and p.suffix == ".py"}
    A_ |= {ROOT / "models/hum_reader/app.pt", D / "queries.zip", D / "melodies_midi.zip", D / "split.json", *OUT.glob("finder_?.pt"), *OUT.glob("tf_*_?.pt")}; return sorted(p.relative_to(W).as_posix() for p in A_)

def guard(part):
    if part != "closed": return
    d = json.loads(DEC.read_text()); assert all(sha(W / f) == h for f, h in d["sha256"].items()), "a file changed after the declaration"; assert not RESULT.exists(), "the final test was already run"; assert sha(D / "queries.zip") == SPLIT["queries_zip_sha256"]
def audio(part):
    guard(part); q = FIN / part / "audio"; q.mkdir(parents=True, exist_ok=True); z = zipfile.ZipFile(D / "queries.zip")
    for n, w in SPLIT["files"].items():
        if w == part and not (q / n.split("/")[-1]).is_file(): (q / n.split("/")[-1]).write_bytes(z.read(n))
    return sorted(q.glob("*.wav"))

class NoVoice(Exception): pass
def align(a):
    """a recording that cannot be read at all is kept on file as not sure, with the reason, and is left out for every method"""
    try: line_up(a)
    except (HumError, NoVoice, ValueError) as e:
        if isinstance(e, ValueError) and not isinstance(e, (HumError, NoVoice)) and "almost nothing" not in str(e): raise
        p, out = a; out.write_text(json.dumps(dict(q=p.stem, s=p.stem.split("_")[2], cost=9., next=1., error=repr(e))))

def line_up(a):
    p, out = a
    from bpdr_sts.full_speed import full_speed; full_speed(); torch.set_num_threads(1)
    song = int(p.stem.split("_")[3]); G_ = tunes(); g, c = contour(p); rng = np.random.default_rng(int(p.stem.split("_")[1])); i = np.flatnonzero(np.isfinite(c))
    if len(i) < 10: raise NoVoice("under 0.8 s of voice")
    c = c[i[0]:i[-1] + 1]; t = (g + STEP / 2)[i[0]:i[-1] + 1]; f = tuning(c[np.isfinite(c)])
    own = [strict(c, G_[song], f + d) for d in (-.25, 0, .25)]; fits = [strict(c, G_[w], f) for w in rng.choice([i for i in G_ if i != song], DECOYS, False)]; b = min(own, key=lambda q: q[0]); L = lambda x: [None if np.isnan(v) else float(v) for v in x]
    out.write_text(json.dumps(dict(q=p.stem, s=p.stem.split("_")[2], song=song, cost=float(own[1][0]), next=float(min(x[0] for x in fits)), decoys=[dict(true=L(x[1])) for x in fits], t=t.tolist(), sung=L(c), true=L(b[1]), seg=b[2].tolist())))

def ruler(part, only=None):
    from multiprocessing import Pool
    A_ = audio(part)[:only]; o = FIN / part / "ruler"; o.mkdir(exist_ok=True); J = [(p, o / (p.stem + ".json")) for p in A_ if not (o / (p.stem + ".json")).is_file()]
    with Pool(4) as P: list(P.imap_unordered(align, J, chunksize=1))
    L = [json.loads(p.read_text()) for p in o.glob("*.json")]; print(part, "lined up", len(L), "of", len(A_), "| could not be read:", [(r["q"], r["error"]) for r in L if "error" in r])

def score(part):
    guard(part); torch.set_num_threads(5); R = A.load(); files = {p.stem: p for p in audio(part)}; Q = [json.loads(p.read_text()) for p in sorted((FIN / part / "ruler").glob("*.json"))]; assert len(Q) == len(files), "not all recordings are lined up"; P = [r for r in Q if r["cost"] < .9 * r["next"]]; Ms = []; T_ = {}; rows = []
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    for a in TF.ARMS:
        for i in (1, 2, 3): M = G.Net(); M.load_state_dict(torch.load(OUT / f"tf_{a}_{i}.pt", weights_only=True)); T_.setdefault(a, []).append(M.eval())
    cut = float(np.mean([c for _, c in Ms]))
    for r in P:
        x, sr, tt, f0, v = S._load_voice(files[r["q"]], "sing"); X = H.features(x, sr, tt, f0, v); h = dict(x=X[:len(X) // 2 * 2], t=tt, f=f0, v=np.asarray(v, bool), e=frame_energy_db(x, sr, tt)); c = np.array(r["sung"], float); ok = np.isfinite(c); t = np.array(r["t"])[ok]; c = c[ok]; T = np.array(r["true"], float)[ok]; WR = [np.array(w["true"], float)[ok] for w in r["decoys"]]; seg = np.array(r["seg"])[ok]; none = np.full(len(t), np.nan); Nt = notes(R.finder, h, R.cut)
        with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(h["x"].astype(np.float32))[None]))[0].numpy() for M, _ in Ms], 0)
        N = H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), h["t"], h["f"], h["v"], h["e"]); play_ = lambda N: (lambda q: hold(t, *q) if len(q[0]) else none)(in_app(N, R)); out = {"today's app": [play_(Nt)], "new model": [play_(N)], "old rules": [play_(hum_notes(h["t"], h["f"], h["v"], h["e"]))]}; E = [[n["on"], n["off"]] for n in Nt] or [[0., 1.]]; f = tuning(c); app = right(out["today's app"][0], T); bad = [q for q in np.unique(seg) if (seg == q).sum() >= 2 and abs(np.median((c - T)[seg == q])) > .5]
        for a, L in T_.items():
            for M in L:
                with torch.no_grad(): xx, pp, g, mid = G.grid(h, f, E); m = M(TF.hide(torch.from_numpy(xx)[None], a), torch.from_numpy(pp)[None], torch.zeros(1, len(pp), dtype=torch.bool))[0].argmax(1).numpy() - G.W + mid
                out.setdefault(a, []).append(m[np.clip(np.searchsorted(g, t) - 1, 0, len(g) - 1)].astype(float))
        for k, L in out.items(): rows.append(dict(k=k, s=r["s"], q=r["q"], z=np.nanmean([[(u := right(y, T)).mean(), np.mean([right(y, w).mean() for w in WR]), np.isnan(y).mean(), np.mean([u[seg == q].mean() > .5 for q in bad]) if bad else np.nan, (u & ~app).mean(), (app & ~u).mean()] for y in L], 0).tolist()))
    who = SPLIT[part]; res = dict(part=part, recordings=len(files), sure=len(P), by_singer={s: sum(r["s"] == s for r in P) for s in who}); who = [s for s in who if res["by_singer"][s]]; Z = {k: np.array([np.nanmean([x["z"] for x in rows if x["k"] == k and x["s"] == s], 0) for s in who]) * 100 for k in dict.fromkeys(x["k"] for x in rows)}; tq = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}[len(who)]
    def gain(a, b): d = (Z[a][:, 0] - Z[a][:, 1]) - (Z[b][:, 0] - Z[b][:, 1]); e = tq * d.std(ddof=1) / len(d) ** .5; return dict(mean=d.mean(), low=d.mean() - e, high=d.mean() + e, singers=d.round(1).tolist())
    print(res); print(f"{'':14s} right wrong  LIFT silent fixed | gained broken ratio")
    for k, z in Z.items(): m = z.mean(0); res[k] = dict(right=m[0], wrong=m[1], lift=m[0] - m[1], silent=m[2], fixed=m[3], gained=m[4], broken=m[5], lift_by_singer=(z[:, 0] - z[:, 1]).round(1).tolist()); print(f"{k:14s} {m[0]:5.1f} {m[1]:5.1f} {m[0] - m[1]:5.1f} {m[2]:5.1f} {m[3]:5.1f} | {m[4]:5.1f} {m[5]:5.1f} {m[4] / max(m[5], 1e-9):5.1f}")
    for a, b in (("new model", "today's app"), ("new model", "old rules"), ("bpdr_rule1", "both_readings"), ("bpdr_rule1", "no_edges"), ("bpdr_rule1", "today's app")): g = res[f"{a} minus {b}"] = gain(a, b); print(f"{a} minus {b}: {g['mean']:+.1f} [{g['low']:.1f}, {g['high']:.1f}] {g['singers']}")
    g = res["new model minus today's app"]; n = res["new model"]; res["PASS"] = bool(g["low"] > 0 and n["gained"] >= 3 * n["broken"]); b1, b2 = res["bpdr_rule1 minus both_readings"], res["bpdr_rule1 minus no_edges"]; res["BPDR_PASS"] = bool(b1["low"] > 0 and b2["low"] > 0); print("NEW MODEL PASSES:", res["PASS"], "| BPDR PASSES:", res["BPDR_PASS"]); (FIN / f"{part}_result.json").write_text(json.dumps(dict(res, rows=rows), indent=1, default=float))
    if part == "build": USED.write_text(json.dumps(used(), indent=1)); print("files used", len(used()))

if __name__ == "__main__":
    FIN.mkdir(exist_ok=True)
    if sys.argv[1] == "declare": assert not DEC.exists(); FILES = json.loads(USED.read_text()); DEC.write_text(json.dumps(dict(date="2026-12-23", closed_singers=SPLIT["closed"], accepted_by_owner="new harm rule and one run", data="all recordings of the closed singers whose right song fits at least 10% better than the best of 7 wrong songs; this choice never looks at a method. A recording with no readable voice (the app says it heard almost nothing, or under 0.8 s of voice) is left out for every method and reported", main="new model = finder A, three runs averaged, today's key and beat way", rule="passes only if (1) lift minus today's lift has its 95% t interval over singers above zero and (2) time gained is at least 3 times time broken, both averaged over singers", bpdr="secondary: Rule 1 wins only if its lift beats both_readings and no_edges, both intervals above zero", known_before="the 3 to 1 rule was chosen after seeing about 4 to 1 on the build singers", refused="too few notes counts as wrong", runs=1, crash="if scoring crashes before the results table prints, a logged bug fix and a new declaration are allowed; after the table has printed nothing is run again", unit="right, gained and broken are shares of singing time", bpdr_note="changed from PLAN before opening: 3 of 4 singers became both intervals above zero over 6 singers", sha256={f: sha(W / f) for f in FILES}), indent=1)); print("declared", len(FILES), "files")
    elif sys.argv[1] == "ruler": ruler(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else: score(sys.argv[2])
