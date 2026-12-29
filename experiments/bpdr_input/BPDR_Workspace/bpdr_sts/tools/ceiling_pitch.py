"""The chooser's own ceiling: OUR starts and lengths, only the semitone made true. python tools/ceiling_pitch.py run PART OF | score"""
from ceiling2 import *
O17 = R / "results/ceiling_pitch"; O17.mkdir(exist_ok=True)
def fix(T, l):
    """our notes; pitch of a note with a true start within .1 s set to the true semitone"""
    T = T.copy(); o = np.abs(T[:, None, 0] - l[None, :, 0]); j = o.argmin(1); k = o.min(1) <= .1; T[k, 2] = np.round(l[j[k], 2]); return T
def run(i, m):
    torch.set_num_threads(1)
    for p in sorted(O15.glob("*.json"))[i::m]:
        f = O17 / p.name
        if f.is_file(): continue
        q = json.loads(p.read_text())
        if q["kind"] == "sung": x = load2(next(d for k, d in jobs() if k == "sung" and p.name == f"sung_{d.name}.json"))
        else: x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max())
        A = AR(q["inside"]); T = fix(A, AR(q["labels"][0])); q["changed"] = int((np.round(T[:, 2]) != np.round(A[:, 2])).sum()); q["semi_notes"] = T.tolist(); q["semi"] = two(x, T, H.next_reader)[3].tolist(); f.write_text(json.dumps(q)); print(f.name, flush=True)
def score():
    from better_search import held
    A = [json.loads(p.read_text()) for p in sorted(O17.glob("*.json"))]
    for name, Q in (("hums", [q for q in A if q["kind"] == "gate"]), ("singing", [q for q in A if q["kind"] == "sung"]), ("new singers", [q for q in A if q["kind"] == "sung" and held(q["name"])])):
        if Q: Z = [dict(q, ours=q["two"]) for q in Q]; print(f"\n{name}: {len(Q)}, notes changed {sum(q['changed'] for q in Q)} of {sum(q['notes'] for q in Q)}"); table(Z, [[AR(l) for l in q["labels"]] for q in Q], [q["name"] if q["kind"] == "sung" else q["name"][:3] for q in Q], ("ours", "semi", "true", "inside", "semi_notes"))
if __name__ == "__main__": score() if sys.argv[1] == "score" else run(int(sys.argv[2]), int(sys.argv[3]))
