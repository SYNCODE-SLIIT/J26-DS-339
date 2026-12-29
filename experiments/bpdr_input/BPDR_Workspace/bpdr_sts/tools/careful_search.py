"""The search of better_search.py that leaves nearly right notes alone (rule in PLAN.md).
python tools/careful_search.py dev PART OF | fresh NAME PART OF | score [NAME]"""
from better_search import *
C3 = R / "results/careful_search"; C3.mkdir(parents=True, exist_ok=True); WAYS = ("t30", "t50", "t50in")
def tries(x, T, first, read, low=.015):
    """start error of every note for every try, neighbours left alone: tries x notes"""
    on, n = T[:, 0], len(x); need = np.abs(H.errors(first, T)) > low; i = np.arange(len(T)); E = np.full((len(TRY), len(T)), 9.)
    for a, v in enumerate(TRY):
        for half in (0, 1):
            m = need & (i % 2 == half)
            if m.any(): E[a, m] = np.abs(H.errors(read(x * H.gain(np.where(m, v, 0.), on, n)), T))[m]
    return E
def pick(E, e0, way):
    best, kept = e0.copy(), np.zeros(len(e0)); low = .03 if way == "t30" else .05
    for a, v in enumerate(TRY): up = E[a] < best - .005; best, kept = np.where(up, E[a], best), np.where(up, v, kept)
    kept[(e0 <= low) | (e0 - best < .01)] = 0
    if way == "t50in": kept[best > .05] = 0
    return kept
def both(x, T, first, old, read, ways):
    out = {}; e0 = np.abs(H.errors(first, T)); E = tries(x, T, first, read, .03 if "t30" in ways else .05)
    for w in ways: k, now = clean(x, T, pick(E, e0, w), first, read); use = agree(now, T) > agree(old, T); out[w] = (now if use else old).tolist(); out[w + "_part"] = part(k, T, len(x)) if use else None
    return out
def dev(i, m):
    from true_notes_limit import jobs
    for kind, d in jobs()[i::m]:
        f = C3 / f"dev_{kind}_{d.name}.json"
        if f.is_file(): continue
        q = json.loads((C / f"ours_{kind}_{d.name}.json").read_text()); T = np.array(json.loads((O / f"{kind}_{d.name}.json").read_text())["inside"]).reshape(-1, 3); x, sr = H._load(d / "input.wav"); x = H._to_rate(x, sr); x = x * min(1., .98 / np.abs(x).max()); a = lambda v: np.array(v).reshape(-1, 3)
        f.write_text(json.dumps(dict({k: q[k] for k in ("kind", "name", "labels", "before", "old", "old_part")}, **both(x, T, a(q["before"]), a(q["old"]), H.next_reader, WAYS))))
def fresh_jobs():
    import reader_data as RD
    full = [("sung", n, 0.) for n in (3, 8, 9, 16, 17, 28, 31, 36, 38, 39, 40)] + [("sung", n, 20.) for n in (1, 2, 18, 19, 33, 37)]; k = [q for q in RD.ready("train") if q[:3] in ("M01", "F04", "F05")]; return full + [("hum", str(q), 0.) for q in np.random.default_rng(0).choice(k, 30, False)]
def fresh(way, i, m):
    import soundfile as sf, reader_labels as L
    from hum_hand_over import sung
    from reader_ceiling import VOC
    for kind, n, at in fresh_jobs()[i::m]:
        f = C3 / f"fresh_{kind}_{n}_{at:.0f}.json"
        if f.is_file(): continue
        d = C3 / "files" / f.stem; d.mkdir(parents=True, exist_ok=True); p = VOC / f"Audio/vocadito_{n}.wav" if kind == "sung" else L.audio(n); x, sr = sf.read(p, always_2d=True); x = x[int(at * sr): int((at + 20) * sr)]; sf.write(d / "input.wav", x, sr); end = len(x) / sr
        if kind == "hum": lab = [sung(n, 20)]
        else:
            lab = []
            for a in ("A1", "A2"): q = np.loadtxt(VOC / f"Annotations/Notes/vocadito_{n}_notes{a}.csv", delimiter=",", ndmin=2); q = q[(q[:, 0] >= at) & (q[:, 0] + q[:, 2] / 2 < at + end)]; lab.append(np.c_[q[:, 0] - at, q[:, 2], np.round(12 * np.log2(q[:, 1] / 440) + 69)].tolist())
        r = H.prepare(d / "input.wav", d)
        if "private" not in r: f.write_text(json.dumps(dict(kind=kind, name=str(n), refused=r["message"]))); continue
        a = lambda v: np.array(v).reshape(-1, 3); s = r["private"]; x, sr = H._load(d / "input.wav"); x = H._to_rate(x, sr); x = x * min(1., .98 / np.abs(x).max()); f.write_text(json.dumps(dict(kind=kind, name=str(n), labels=lab, before=s["read_before"], old=s["read_after"], old_part=r["part_changed"], **both(x, a(s["inside_notes"]), a(s["read_before"]), a(s["read_after"]), H.next_reader, (way,)))))
def score(ways, pre):
    from reader_ceiling import f1; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
    hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0; ar = lambda v: np.array(v, float).reshape(-1, 3); Q = [json.loads(p.read_text()) for p in sorted(C3.glob(pre + "_*.json"))]; print("refused:", [(q["name"], q["refused"]) for q in Q if "refused" in q]); Q = [q for q in Q if "refused" not in q]
    for w in ways:
        rng = np.random.default_rng(0); B, tot, soft = [], np.zeros(2, int), []
        for kind in ("hum", "sung"):
            Z = [q for q in Q if q["kind"] == kind]; S = {k: np.array([np.mean([f1(ar(q[k]), ar(l)) for l in q["labels"]]) for q in Z]) for k in ("before", "old", w)}; h = np.zeros(2, int); o = np.zeros(2, int)
            for q in Z:
                for l in q["labels"]: u, a, b = (hit(ar(q[k]), ar(l)) for k in ("before", "old", w)); h += [(b & ~a).sum(), (a & ~b).sum()]; o += [(b & ~u).sum(), (u & ~b).sum()]
            d = S[w] - S["old"]; B.append(d[rng.integers(0, len(d), (4000, len(d)))].mean(1)); tot += h; p = 100 * np.mean([q["old_part"] if q[w + "_part"] is None else q[w + "_part"] for q in Z]); p0 = 100 * np.mean([q["old_part"] for q in Z]); soft.append((p, p0)); print(f"{pre} {w} {kind} n {len(Z)}: untouched {S['before'].mean():.1f} | 1.2 {S['old'].mean():.1f} | new {S[w].mean():.1f} ({d.mean():+.1f}) helped/harmed against 1.2 {h[0]}/{h[1]}, against untouched {o[0]}/{o[1]} | softened {p0:.1f}% -> {p:.1f}%")
        b = (B[0] + B[1]) / 2; s = np.array(soft).sum(0); print(f"   together {b.mean():+.1f}", np.percentile(b, [2.5, 97.5]).round(1), f"helped per harmed {tot[0] / max(1, tot[1]):.1f}, softened x{s[0] / s[1]:.2f}")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "dev": dev(int(a[1]), int(a[2]))
    elif a[0] == "fresh": fresh(a[1], int(a[2]), int(a[3]))
    else: score((a[1],) if len(a) > 1 else WAYS, "fresh" if len(a) > 1 else "dev")
