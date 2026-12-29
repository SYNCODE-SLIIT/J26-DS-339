"""Component 1, candidate 2.2 = 2.0 with the note chooser. Rules in PLAN.md (NOTE CHOOSER, Go 2 and the one test).
python tools/version22.py try ARM PART OF | score try   (the one test is in version23.py)"""
from version2 import *
import chooser as C2
O18 = R / "results/version22"; O18.mkdir(exist_ok=True)
def models(part, arm, who):
    out = []
    for p in sorted(C2.O16.glob(f"{part}_{arm}_{who}_?.pt")): M = C2.Chooser(); M.load_state_dict(torch.load(p, weights_only=True)); out.append(M.eval())
    assert out, (part, arm, who); return out
def choose(T, X, Ms, cut):
    """our notes, with the pitch of the changed ones put on the chosen semitone"""
    r = dict(T=T, x=X); c = C2.changes(np.mean([C2.ask(M, r) for M in Ms], 0), cut); T = T.copy(); k = c != 0; T[k, 2] = np.round(T[k, 2]) + c[k]; return T, int(k.sum())
def cuts(arm):
    """for each person the cut that was best for the others, and the best for all; printed by chooser.py score and stored there"""
    return json.loads((C2.O16 / f"cuts_{arm}.json").read_text())
def facts_of(q, x):
    if q["kind"] != "sung": z = np.load(RD.OUT / f"{q['name']}.npz"); return C2.facts(AR(q["inside"]), z["t"], z["f"], z["v"], z["e"])
    from bpdr_sts.decomposition import extract_f0_independent as F; from bpdr_sts.note_repair import frame_energy_db; from bpdr_sts.preprocess import preprocess_universal_vocal as pre
    z, _ = pre(x.astype(np.float32), H.SR, enable_hdemucs=False); t, f, v = F(z, H.SR)[:3]; return C2.facts(AR(q["inside"]), t, f, v, frame_energy_db(z, H.SR, t))
def go(arm, i, m):
    torch.set_num_threads(1); K_ = cuts(arm)
    for p in sorted(list(O14.glob("gate_*.json")) + list(O14.glob("sung_*.json")), key=lambda p: p.name[::-1])[i::m]:
        f = O18 / p.name
        if f.is_file(): continue
        q = json.loads(p.read_text())
        if q["kind"] == "sung": x = load2(next(d for k, d in jobs() if k == "sung" and p.name == f"sung_{d.name}.json")); Ms = models("gate", arm, "*"); cut = K_["all"]
        else: x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); w = q["name"][:3]; Ms = models("gate", arm, w); cut = K_[w]
        T, n = choose(AR(q["inside"]), facts_of(q, x), Ms, cut); r = two(x, T, H.next_reader)[3].tolist() if n else q["two"]; f.write_text(json.dumps(dict(q, chosen=T.tolist(), moved=n, new=r)))
def score(mode):
    from better_search import held
    A = [json.loads(p.read_text()) for p in sorted(O18.glob("*.json"))]
    for name, Q in ((("hums", [q for q in A if q["kind"] == "gate"]), ("singing", [q for q in A if q["kind"] == "sung"]), ("new singers", [q for q in A if q["kind"] == "sung" and held(q["name"])])) if mode == "try" else (("TEST2 hums", [q for q in A if q["kind"] == "test2"]),)):
        if not Q: continue
        who = [q["name"] if q["kind"] == "sung" else q["name"][:3] for q in Q]; LL = [[AR(l) for l in q["labels"]] for q in Q]; print(f"\n{name}: {len(Q)}, notes moved {sum(q['moved'] for q in Q)} of {sum(q['notes'] for q in Q)} (gain against 2.0, shown as ours)"); table([dict(q, v12=q["ours"], ours=q["two"]) for q in Q], LL, who, ("before", "v12", "ours", "new", "inside", "chosen"))
        if name != "singing": print("  by person, 2.0 then 2.2:", {p: [round(float(np.mean([f1(whole(Q[i][k]), LL[i][0]) for i, w in enumerate(who) if w == p])), 1) for k in ("two", "new")] for p in sorted(set(who))} if mode == "test" or name == "hums" else "")
if __name__ == "__main__":
    a = sys.argv
    if a[1] == "try": go(a[2], int(a[3]), int(a[4]))
    else: score(a[2])
