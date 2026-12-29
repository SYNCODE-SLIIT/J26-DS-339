"""Notes in order against five known notes. No note times exist, so only the order is judged; notes too many count against.
meant: the played tune, moved by one whole shift per recording (the median of the authors' hand measurements minus the tune, the same for every version). sung: the hand measurements, rounded.
chance: the same notes against the other tunes. python tools/imitation_score.py SIDE"""
import sys; from imitation_cut import *
def order(a, b):
    """longest run of equal notes in the same order"""
    D = np.zeros((len(a) + 1, len(b) + 1), int)
    for i, p in enumerate(a):
        for j, q in enumerate(b): D[i + 1, j + 1] = D[i, j] + 1 if p == q else max(D[i, j + 1], D[i + 1, j])
    return int(D[-1, -1])
def f1(T, l): a = [int(round(q[2])) for q in T or []]; return 200 * order(a, l) / max(1, len(a) + len(l))
def load(side, O=None):
    H, Q, out = {}, [json.loads(p.read_text()) for p in sorted((O or OUT / f"{side}_out").glob("*.json"))], []; h = OUT / f"{side}_hand.json"
    if not h.is_file(): z = archive(); h.write_text(json.dumps({w: {str(k): v for k, v in hand(w, z).items()} for w in split()[side + "_people"]}))
    H = json.loads(h.read_text())
    for q in Q:
        v = np.array(H[q["who"]].get(str(q["trial"]), [np.nan] * 5), float)
        if np.isfinite(v).sum() < 4: continue
        s = int(np.round(np.nanmedian(v - q["notes"]))); q.update(meant_l=[n + s for n in q["notes"]], sung_l=[int(round(a)) if np.isfinite(a) else 0 for a in v]); out.append(q)
    print(f"{side}: {len(Q)} recordings, {len(Q) - len(out)} without enough hand measurements"); return out
VERSIONS = dict(raw="untouched", one="1.2.0", two="2.0", three="2.3", chosen="chooser on all")
def show(Q, V=VERSIONS, base="two"):
    rng = np.random.default_rng(0); W = sorted({q["who"] for q in Q}); mean = lambda f: np.array([np.mean([f(q) for q in Q if q["who"] == w]) for w in W]); L = {}
    for q in Q: L[q["tune"]] = q["meant_l"]
    print("\nby person                 meant  sung | notes read (5 true) below 65 Hz | refused | chance")
    for k, n in V.items():
        ch = np.mean([np.mean([f1(q[k], [m - l[0] + q["meant_l"][0] for m in l]) for t, l in L.items() if t != q["tune"]]) for q in Q]); print(f"{n:24s} {mean(lambda q: f1(q[k], q['meant_l'])).mean():6.1f} {mean(lambda q: f1(q[k], q['sung_l'])).mean():5.1f} | {np.mean([len(q[k] or []) for q in Q]):5.2f} {np.mean([sum(z[2] < 36 for z in q[k] or []) for q in Q]):5.2f} | {sum(q[k] is None for q in Q)} | {ch:.1f}")
    print("hand notes that are the meant semitone: %.1f%%" % (100 * np.mean([np.mean([a == b for a, b in zip(q["meant_l"], q["sung_l"])]) for q in Q])))
    for k in V:
        if k != base:
            for l in ("meant_l", "sung_l"): g = mean(lambda q: f1(q[k], q[l])) - mean(lambda q: f1(q[base], q[l])); print(f"  {V[k]} minus {V[base]}, {l[:-2]}: {g.mean():+.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)}")
    print("called humming", sum(q["kind"] == "humming" for q in Q), "of", len(Q), "| inside notes:", np.mean([len(q["sung"]) for q in Q]).round(2), "a recording, meant %.1f, sung %.1f" % (mean(lambda q: f1(q["sung"], q["meant_l"])).mean(), mean(lambda q: f1(q["sung"], q["sung_l"])).mean()), "| with the chooser meant %.1f, sung %.1f" % (mean(lambda q: f1(q["meant"], q["meant_l"])).mean(), mean(lambda q: f1(q["meant"], q["sung_l"])).mean()))
if __name__ == "__main__": show(load(sys.argv[1]))
