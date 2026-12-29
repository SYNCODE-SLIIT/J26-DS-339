"""Candidate 2.4: 2.0's method steered by GAME (others' work, MIT) where the recording is not called humming. Rule in PLAN.md. python tools/version24.py game | run PART OF | score"""
from version2 import *
O20 = R / "results/version24"; (O20 / "game").mkdir(parents=True, exist_ok=True); O19 = R / "results/version23"
def files():
    L_ = []
    for p in sorted(O19.glob("*.json")):
        q = json.loads(p.read_text())
        if q["kind"] == "sung" or not q["hum"]: L_.append((p, q))
    return L_
def sound(p, q):
    if q["kind"] == "sung": return load2(next(d for k, d in jobs() if k == "sung" and p.name == f"sung_{d.name}.json"))
    x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; return x * min(1., .98 / np.abs(x).max())
def game():
    import tempfile, time, soundfile as sf, game_notes as G
    t0 = time.time(); G.warm(); print("start", round(time.time() - t0, 1), "s"); used = []
    for p, q in files():
        f = O20 / "game" / p.name
        if f.is_file(): continue
        with tempfile.TemporaryDirectory() as d: x = sound(p, q); sf.write(d + "/a.wav", x, H.SR); t = time.time(); N = G.notes(Path(d) / "a.wav")
        if N is None: print(p.name, "FAILED", G.why); continue
        used.append((time.time() - t) / (len(x) / H.SR)); f.write_text(json.dumps([[a, b - a, m] for a, b, m in N]))
    if used: print("seconds of work for one second of sound: median", round(float(np.median(used)), 2), "most", round(max(used), 2))
    print("files", len(list((O20 / "game").glob("*.json"))), "of", len(files()))
def run(i, m):
    torch.set_num_threads(1)
    for p, q in files()[i::m]:
        f = O20 / p.name
        if f.is_file(): continue
        T = AR(json.loads((O20 / "game" / p.name).read_text())); r = q["two"]; n = 0
        if len(T) >= 3: y, S, r1, r = two(sound(p, q), T, H.next_reader); r = r.tolist(); n = int(S.sum())
        f.write_text(json.dumps(dict(q, game=T.tolist(), by_game=r, game_steadied=n)))
def score():
    from better_search import held
    A = [json.loads(p.read_text()) for p in sorted(O20.glob("*.json"))]
    for name, Q in (("new singers", [q for q in A if q["kind"] == "sung" and held(q["name"])]), ("all singers", [q for q in A if q["kind"] == "sung"]), ("hums not called humming", [q for q in A if q["kind"] != "sung"])): print(f"\n{name}: {len(Q)} (gain against 2.0, shown as ours; inside = our notes, game = GAME's notes)"); table([dict(q, ours=q["two"]) for q in Q], [[AR(l) for l in q["labels"]] for q in Q], [q["name"] if q["kind"] == "sung" else q["name"][:3] for q in Q], ("before", "ours", "by_game", "inside", "game"))
if __name__ == "__main__": {"game": game, "score": score}[sys.argv[1]]() if len(sys.argv) == 2 else run(int(sys.argv[2]), int(sys.argv[3]))
