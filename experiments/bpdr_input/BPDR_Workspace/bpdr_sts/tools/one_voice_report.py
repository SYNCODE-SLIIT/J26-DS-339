"""ONE VOICE: comparison by the written rules. python tools/one_voice_report.py kind PART OF | all"""
import json, pickle, sys
import numpy as np
from one_voice import *
def kind(part, of):
    from bpdr_sts import voice_kind as V
    L, g = BP.load(); FO = BP.folds(L, g); held = sorted(set(FO[0][0]) | set(FO[1][0])); J = [(BP.D / f"{L[i]['k']}.wav", a, 2) for i in held for a in range(3)] + [(BP.D.parent / "LyricsWav" / f"{L[i]['k']}_lyrics.wav", a, 0) for i in held for a in range(2)]; hu = {p.stem: p for i in (1, 2) for p in (W / f"datasets/humtrans_r{i}/audio").glob("*.wav")}; J += [(hu[k], 0, 1) for k in RD.ready("dev") if k in hu]; out = []; tmp = O / f"tmp_kind{part}.wav"
    for p, a, k in J[part::of]:
        m = sf.info(p); T = 9 if k == 0 else 20; end = m.duration - T
        if end <= 0 and a: continue
        s = max(0, end * (a / 2 if k == 2 else (a + 1) / 4)) if k != 1 else 0; x, sr = sf.read(p, start=int(s * m.samplerate), frames=int(T * m.samplerate), dtype="float32"); x = x if x.ndim == 1 else x[:, 1] if k == 2 else x.mean(1); sf.write(tmp, x, sr, subtype="FLOAT")
        try: y, sr, t, f, v = S._load_voice(tmp, "sing"); q = V.tell(y, sr, t, f, v)["kind"]
        except ValueError: continue
        out.append((f"{k}", float(q == V.KINDS[k])))
    tmp.unlink(missing_ok=True); (O / f"kindpart_{part}.json").write_text(json.dumps(out)); print(part, len(out))
def report():
    NAMES = dict(sing_starts="note starts, 15 new singers", hum_notes="right notes, humming", hum_key="right key, humming", hum_beat="right beat, humming", right="right notes, untrained", lift="LIFT, untrained", mir_key="key class, MIR-1K new singers", band="closeness to the band", kind="kind of voice"); D_ = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(O.glob("test_*.json"))}; rng = np.random.default_rng(0); arms = ("separate", "plain", "bpdr", "band", "both"); sd = [s for s in "123" if all(f"{a}_{s}" in D_ for a in arms)]; print("runs", sd)
    def mean(q, m):       # every person (or kind) counts the same where there are few people
        v = np.array([x for _, x in q]); w = np.array([a for a, _ in q]); return 100 * (np.mean([v[w == z].mean() for z in np.unique(w)]) if m in ("lift", "right", "kind") else v.mean())
    print(f"{'':32s}" + "".join(f"{a:>10s}" for a in arms))
    for m, n in NAMES.items(): print(f"{n:32s}" + "".join(f"{np.mean([mean(D_[f'{a}_{s}'][m], m) for s in sd]):10.1f}" if D_[f"{a}_1"][m] else f"{'-':>10s}" for a in arms), "  runs, plain:", [round(float(mean(D_[f"plain_{s}"][m], m)), 1) for s in sd])
    val = lambda a, m: np.mean([[x for _, x in D_[f"{a}_{s}"][m]] for s in sd], 0) * 100; grp = lambda m: np.array([a for a, _ in D_[f"plain_{sd[0]}"][m]])
    def ci(d, w, m):
        u = np.unique(w); ix = rng.integers(0, len(u), (4000, len(u)))
        if m in ("lift", "right"):       # four people only: draw recordings again inside each person
            return np.round(np.r_[np.mean([d[w == z].mean() for z in u]), np.percentile(np.mean([d[w == z][rng.integers(0, (w == z).sum(), (4000, (w == z).sum()))].mean(1) for z in u], 0), [2.5, 97.5])], 1)
        T = np.array([d[w == z].sum() for z in u]); C = np.array([(w == z).sum() for z in u]); return np.round(np.r_[d.mean(), np.percentile(T[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])], 1)
    print("\nplain minus separate parts [interval]")
    for m in ("sing_starts", "hum_notes", "hum_key", "hum_beat", "right", "lift", "mir_key"):
        a, b = val("plain", m), val("separate", m)
        if len(a) == len(b): print(f"  {NAMES[m]:32s}", ci(a - b, grp(m), m))
        else: print(" ", m, "different number of recordings", len(a), len(b))
    for sw, on, off in (("BPDR", ("bpdr", "both"), ("plain", "band")), ("BAND", ("band", "both"), ("plain", "bpdr"))):
        print(f"\n{sw} on minus off")
        for m in ("lift", "right", "mir_key", "hum_key", "hum_beat", "sing_starts", "hum_notes"):
            X = [val(a, m) for a in (*on, *off)]
            if len({len(x) for x in X}) == 1: d = (X[0] + X[1] - X[2] - X[3]) / 2; print(f"  {NAMES[m]:32s}", ci(d, grp(m), m), "each run", [round(float(np.mean([mean(D_[f"{a}_{s}"][m], m) for a in on]) - np.mean([mean(D_[f"{a}_{s}"][m], m) for a in off])), 1) for s in sd])
            else: print(" ", m, "different number of recordings", [len(x) for x in X])
if __name__ == "__main__":
    if sys.argv[1] == "all": report()
    else: kind(int(sys.argv[2]), int(sys.argv[3]))
