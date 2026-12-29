"""Candidate 2.3 = 2.0 plus the note chooser only when the recording is called humming. Rule in PLAN.md.
python tools/version23.py learn | route PART OF | score | base PART OF | test PART OF | testscore"""
from version22 import *
import pickle, train_voice_kind as VK
from bpdr_sts import voice_kind as V
O19 = R / "results/version23"; O19.mkdir(exist_ok=True); LEFT_V = {}
def recogniser(who):
    """hums: trained without this person, the recipe of tools/train_voice_kind.py (NUS clips and hums of the others)"""
    if who not in LEFT_V:
        N = pickle.loads((R / "results/open_parts/nus.pkl").read_bytes()); f = O19 / "hums.pkl"; LEFT_V[who] = VK.train(N + [q for q in pickle.loads(f.read_bytes()) if q[1] != who])
    return LEFT_V[who]
def learn_hums(i, m):
    """the same 150 or so hums and the same numbers as the recogniser in use"""
    import note_repair_eval as E
    S = set(json.loads((R / "results/one_tune/split.json").read_text())["train"]); hum = [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] in RD.WHO and k.split("_")[1] in S]; hum = hum[::max(1, len(hum) // 150)]
    return [VK.one((E.H / f"audio/{k}.wav", 0.0, 1, k[:3], "h" + k.split("_")[1])) for k in hum[i::m]]
def says(x, W):
    from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    z, _ = pre(x.astype(np.float32), H.SR, enable_hdemucs=False); t, f, v = F(z, H.SR)[:3]; T, M = V.windows(z, H.SR, t, f, v); return V.odds(M, W).mean(0).round(4).tolist() if len(T) else [0, 0, 0]
def route(i, m):
    torch.set_num_threads(1); now = json.loads(V.WEIGHTS.read_text())
    for p in sorted(O18.glob("*.json"))[i::m]:
        f = O19 / p.name; q = json.loads(p.read_text())
        if f.is_file(): continue
        if q["kind"] == "sung": x = load2(next(d for k, d in jobs() if k == "sung" and p.name == f"sung_{d.name}.json")); W = now
        else: x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); W = recogniser(q["name"][:3])
        c = says(x, W); f.write_text(json.dumps(dict(q, kind_chance=c, hum=bool(np.argmax(c) == 1), routed=q["new"] if np.argmax(c) == 1 else q["two"])))
def score():
    from better_search import held
    A = [json.loads(p.read_text()) for p in sorted(O19.glob("*.json")) if not p.name.startswith("test2")]
    for name, Q in (("hums", [q for q in A if q["kind"] == "gate"]), ("singing", [q for q in A if q["kind"] == "sung"]), ("new singers", [q for q in A if q["kind"] == "sung" and held(q["name"])])): print(f"\n{name}: {len(Q)}, called humming {sum(q['hum'] for q in Q)} (gain against 2.0, shown as ours)"); table([dict(q, ours=q["two"]) for q in Q], [[AR(l) for l in q["labels"]] for q in Q], [q["name"] if q["kind"] == "sung" else q["name"][:3] for q in Q], ("before", "ours", "new", "routed"))
    G = []                                              # is the harm in singing one shift of the whole recording?
    for q in A:
        if q["kind"] == "sung": l = [AR(z) for z in q["labels"]]; c = AR(q["chosen"]); s = {d: np.mean([f1(np.c_[c[:, :2], np.round(c[:, 2]) + d], z) for z in l]) for d in (-1, 0, 1)}; G.append((np.mean([f1(whole(q["inside"]), z) for z in l]), s[0], max(s.values())))
    print("\nsinging, our notes / chosen / chosen with the best whole shift:", np.mean(G, 0).round(1))
def base(i, m): torch.set_num_threads(1); hums("test2", i, m)                       # notes of 2.0; must be finished for all parts before `test`
def test(i, m):
    """test2, opened once: 1.2.0, 2.0 and 2.3 on the same hums. Person left out of the note finder, the chooser and the recogniser"""
    torch.set_num_threads(1); names = json.loads((O11 / "split.json").read_text())["test2"]; assert all((O13 / f"test2_{k}.json").is_file() for k in names), "run base first"; assert len(list(C2.O16.glob("test2_A_*.pt"))) == 18
    for k in names[i::m]:
        f = O19 / f"test2_{k}.json"; q = json.loads((O13 / f"test2_{k}.json").read_text())
        if f.is_file() or not q: continue
        q["kind"] = "test2"; x, sr = H._load(L.audio(k)); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); l = written(k, q["labels"][0])[0]; A = AR(q["inside"]); c = says(x, recogniser(k[:3])); hum = bool(np.argmax(c) == 1); T, n = choose(A, facts_of(q, x), models("test2", "A", k[:3]), 0.); old = two(x, A, H.next_reader)[3].tolist(); new = two(x, T, H.next_reader)[3].tolist() if n else old
        f.write_text(json.dumps(dict(q, labels=[l[l[:, 0] < 9.8].tolist()], two=old, chosen=T.tolist(), moved=n, notes=len(T), new=new, kind_chance=c, hum=hum, routed=new if hum else old)))
def testscore():
    Q = [json.loads(p.read_text()) for p in sorted(O19.glob("test2_*.json"))]; who = [q["name"][:3] for q in Q]; LL = [[AR(l) for l in q["labels"]] for q in Q]; print(f"TEST2: {len(Q)} hums, called humming {sum(q['hum'] for q in Q)}, notes moved {sum(q['moved'] for q in Q)} of {sum(q['notes'] for q in Q)}. `routed` is 2.3 and decides; `new` = chooser always, information only"); table([dict(q, v12=q["ours"], ours=q["two"]) for q in Q], LL, who, ("before", "v12", "ours", "routed", "new")); print("by person, untouched / 1.2.0 / 2.0 / 2.3:", {p: [round(float(np.mean([f1(whole(q[k]), l[0]) for q, l, w in zip(Q, LL, who) if w == p])), 1) for k in ("before", "ours", "two", "routed")] for p in sorted(set(who))})
if __name__ == "__main__":
    if sys.argv[1] == "score": score()
    elif sys.argv[1] == "testscore": testscore()
    elif sys.argv[1] in ("base", "test"): (base if sys.argv[1] == "base" else test)(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "learn":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(3) as E: (O19 / "hums.pkl").write_bytes(pickle.dumps([q for z in E.map(learn_hums, range(6), [6] * 6) for q in z if q]))
    else: route(int(sys.argv[2]), int(sys.argv[3]))
