"""Would a better note model help version 2.0? The same method steered by the TRUE notes. Rule in PLAN.md. python tools/ceiling2.py run PART OF | score"""
from version2 import *
O15 = R / "results/ceiling2"; O15.mkdir(exist_ok=True)
def run(i, m):
    torch.set_num_threads(1)
    for p in (sorted(O14.glob("gate_*.json"))[::2] + sorted(O14.glob("sung_*.json"))[::2])[i::m]:
        f = O15 / p.name
        if f.is_file(): continue
        q = json.loads(p.read_text())
        if q["kind"] == "sung": x = load2(next(d for k, d in jobs() if k == "sung" and p.name == f"sung_{d.name}.json"))
        else: x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max())
        T = AR(q["labels"][0]).copy(); T = T[T[:, 0] + T[:, 1] <= len(x) / H.SR + .05]; q["true"] = two(x, T, H.next_reader)[3].tolist(); f.write_text(json.dumps(q)); print(f.name, flush=True)
def score():
    from better_search import held
    A = [json.loads(p.read_text()) for p in sorted(O15.glob("*.json"))]
    for name, Q in (("hums", [q for q in A if q["kind"] == "gate"]), ("singing", [q for q in A if q["kind"] == "sung"]), ("new singers", [q for q in A if q["kind"] == "sung" and held(q["name"])])):
        if Q: Z = [dict(q, ours=q["two"], v12=q["ours"]) for q in Q]; print(f"\n{name}: {len(Q)} (gain is against 2.0 with our notes, shown as ours)"); table(Z, [[AR(l) for l in (q["labels"][1:] if q["kind"] == "sung" and len(q["labels"]) > 1 else q["labels"])] for q in Q], [q["name"] if q["kind"] == "sung" else q["name"][:3] for q in Q], ("v12", "ours", "true", "inside"))
if __name__ == "__main__": score() if sys.argv[1] == "score" else run(int(sys.argv[2]), int(sys.argv[3]))
