"""Component 1, candidate 2.0. Steady only the notes the reader still hears differently from us after 1.2.0; keep the person's own samples everywhere else; take back what did not help.
python tools/version2.py try PART OF | test PART OF | score try|test"""
from sure_gate import *
O14 = R / "results/version2"; O14.mkdir(exist_ok=True); LONG, DEEP, QUIET, EDGE, BORDER = .11, 2., 40., .012, .05
def heard(r, N):
    """is every inside note read at the right time, at its pitch and in one piece"""
    return (np.abs(H.errors(r, N)) <= .05) & np.array([((r[:, 0] > s + .06) & (r[:, 0] < s + d - .05)).sum() == 0 if len(r) else False for s, d, _ in N], bool)
def two(x, T, reader, rounds=4):
    """T: inside notes (start, length, sung pitch). Returns the sound, which notes were steadied, the reading of 1.2.0, the reading now"""
    y1, k1, first, r1 = H.shape(x, T, reader); N = whole(T); n = len(N); on, end = N[:, 0], N[:, 0] + N[:, 1]; ok1 = heard(r1, N); S = ~ok1 & (.5 - np.abs(T[:, 2] - N[:, 2]) >= BORDER)
    if not S.any(): return y1, S, r1, r1
    V = Voice(x, H.SR); t, sung = V.tp, np.isfinite(V.m); gap = np.r_[True, on[1:] - end[:-1] > GAP]; ts = np.arange(len(x)) / H.SR
    def sound(S, w, k):
        y, P, M = V.m.copy(), [], []
        for i in np.flatnonzero(S):
            a = on[i] + min(w[i], .5 * N[i, 1]); y[(t >= a) & (t < end[i]) & sung] = N[i, 2]; M.append((on[i], end[i]))
            if gap[i] and w[i] > 0: P.append((on[i] - .15, a, QUIET))
            if i and not gap[i] and N[i - 1, 2] == N[i, 2]: b = max(on[i - 1] + .4 * N[i - 1, 1], on[i] - LONG); y[(t >= b) & (t < on[i]) & sung] = N[i, 2] - DEEP; M.append((b, on[i]))
        m = np.zeros(len(x))
        for a, b in M: m = np.maximum(m, np.clip(np.minimum((ts - a + EDGE) / EDGE, (b - ts + EDGE) / EDGE), 0, 1))
        return (x * (1 - m) + V.make(y) * m) * H.gain(np.where(S, k, k1), on, len(x)) * soft(V, P)
    w, k = np.zeros(n), np.zeros(n); bw, bk, best = w.copy(), k.copy(), np.full(n, 9.)
    for _ in range(rounds):
        e = H.errors(reader(sound(S, w, k)), N); up = np.abs(e) < best; best = np.where(up, np.abs(e), best); bw, bk = np.where(up, w, bw), np.where(up, k, bk); far = (np.abs(e) > .015) & (np.abs(e) < 1); w = np.where(far, np.clip(w - .8 * e, 0, LATEST), w); k = np.where(far & (((e > 0) & (w == 0)) | ((e < 0) & (w >= LATEST))), np.clip(k - .7 * e / .06, -1, 1), k)
    for _ in range(2):
        y = sound(S, bw, bk); r = reader(y); now = heard(r, N); lost = ok1 & ~now; near = lost | np.r_[lost[1:], False] | np.r_[False, lost[:-1]]; drop = S & (~now | near)
        if not drop.any(): break
        S = S & ~drop
        if not S.any(): return y1, S, r1, r1
    else: y = sound(S, bw, bk); r = reader(y); now = heard(r, N)
    return (ready2(y), S, r1, r) if now.sum() > ok1.sum() else (y1, S & False, r1, r1)
def ready2(y): return y * min(1., .98 / np.abs(y).max())
def go(mode, i, m):
    torch.set_num_threads(1); from hum_hand_over import sung
    if mode == "test":
        hums("test", i, m); J = [("test", p) for p in sorted(O13.glob("test_*.json"))[i::m]]
    else: J = ([("gate", p) for p in sorted(O13.glob("gate_*.json"))[::3]] + [("sung", d) for kind, d in jobs() if kind == "sung"])[i::m]
    for kind, p in J:
        f = O14 / f"{kind}_{p.name if kind == 'sung' else p.stem}.json"
        if f.is_file(): continue
        if kind == "sung": q = json.loads((C / f"sung_{p.name}.json").read_text()); x = load2(p); lab = [whole(l).tolist() for l in q["labels"][1:]]
        else:
            q = json.loads(p.read_text())
            if not q: continue
            x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); l = written(q["name"], q["labels"][0])[0]; lab = [l[l[:, 0] < 9.8].tolist()]
        T = AR(q["inside"]); y, S, r1, r = two(x, T, H.next_reader); f.write_text(json.dumps(dict(name=q["name"], kind=kind, inside=q["inside"], labels=lab, before=q["before"], ours=r1.tolist(), two=r.tolist(), steadied=int(S.sum()), notes=len(S))))
def score(mode):
    from better_search import held
    A = [json.loads(p.read_text()) for p in sorted(O14.glob("*.json"))]
    for name, Q in ((("hums", [q for q in A if q["kind"] == "gate"]), ("singing", [q for q in A if q["kind"] == "sung"]), ("new singers", [q for q in A if q["kind"] == "sung" and held(q["name"])])) if mode == "try" else (("TEST hums", [q for q in A if q["kind"] == "test"]),)):
        if not Q: continue
        who = [q["name"] if q["kind"] == "sung" else q["name"][:3] for q in Q]; LL = [[AR(l) for l in q["labels"]] for q in Q]; print(f"\n{name}: {len(Q)}, notes steadied {100 * sum(q['steadied'] for q in Q) / sum(q['notes'] for q in Q):.0f}%"); table(Q, LL, who, ("before", "ours", "two", "inside"))
        if mode == "test":
            for p in sorted(set(who)): I = [i for i, w in enumerate(who) if w == p]; print("  ", p, *[round(float(np.mean([f1(whole(Q[i][k]), LL[i][0]) for i in I])), 1) for k in ("before", "ours", "two")])
if __name__ == "__main__": score(sys.argv[2]) if sys.argv[1] == "score" else go(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
