"""Ordinary sentences sung on real hums: are the words still there? Rule in PLAN.md (Clear words, third test). WAYS=how:above:pace,... python tools/clear_words2.py [last]
how: old/world/mix; above: n (as it was) or semitones over the speaking voice; pace: 0 or times the spoken time"""
import json, os, sys
from clear_words import *
L = R.parent / "datasets/librispeech_dev2/LibriSpeech/dev-clean-2"; O2 = R / "results/clear_words3"; WAYS = os.environ.get("WAYS", "old:n:0,old:3:0,old:1:0,old:1:1,mix:1:1").split(",")
def one(a):
    from math import gcd; from scipy.signal import resample_poly; from tune_helper import better as B; from component1.handover import next_reader
    f, text, hum = a; x, sr = sf.read(f); g = gcd(sr, 22050); x = resample_poly(x, 22050 // g, sr // g); h = sound(hum)[: 10 * 22050]; n = Path(f).stem; sf.write(O2 / f"{n}__said.wav", x, 22050); out = dict(text=text)
    for q in WAYS:
        how, ab, pace, *more = q.split(":"); k = q.replace(":", "_")
        try:
            w, V = B.plan(x, h, pace=float(pace), above=None if ab == "n" else float(ab), finder=more[0] if more else "old", talk=float(more[1]) if len(more) > 1 else 0.); v = V[0]; y = B.render(w, v, how); sf.write(O2 / f"{n}__{k}.wav", y, 22050); N = next_reader(y); best = 0
            for shift in np.arange(-.5, .51, .05):
                g = np.arange(0, len(y) / 22050, .01); want = np.full(len(g), np.nan); got = want.copy()
                for z in v["notes"]:
                    if not z["steps"]: m = (g >= z["onset_s"] + shift + .05) & (g < z["onset_s"] + shift + z["duration_s"] * .7); want[m] = z["midi"]
                for o, d, m in N: got[(g >= o) & (g < o + d)] = m
                z = np.isfinite(want) & np.isfinite(got); best = max(best, 100 * np.mean(want[z] == got[z]) if z.any() else 0)
            out[k] = [round(float(best), 1), round(len(y) / 22050, 1), len(w.syl)]
        except B.CanNot as e: out[k] = None; print(n, q, e, flush=True)
    return n, out
if __name__ == "__main__":
    import reader_data as RD, reader_labels as LB
    O2.mkdir(exist_ok=True); rng = np.random.default_rng(3); P = sorted(p for p in L.iterdir() if p.is_dir()); P = [P[i] for i in rng.permutation(len(P))]; P = P[12:24] if LAST else P[:12]; K = [k for k in RD.ready("train") if LB.audio(k)]; K = [K[i] for i in np.random.default_rng(4).permutation(len(K))]; K = K[12:24] if LAST else K[:12]; J = []
    for p, k in zip(P, K):
        T = [l.split(" ", 1) for t in sorted(p.rglob("*.trans.txt")) for l in t.read_text().splitlines()]; T = [(i, t) for i, t in T if 5 <= sf.info(next(p.rglob(i + ".flac"))).duration <= 9]; i, t = T[int(rng.integers(len(T)))]; J.append((str(next(p.rglob(i + ".flac"))), t, str(LB.audio(k))))
    with ProcessPoolExecutor(3) as E: Z = dict(E.map(one, J))
    F = [str(O2 / f"{n}__{k}.wav") for n in Z for k in ["said"] + [q.replace(":", "_") for q in WAYS if Z[n].get(q.replace(":", "_"))]]
    with ProcessPoolExecutor(2) as E: H = dict(E.map(say, F, chunksize=2))
    sc = lambda n, k: 100 * sum(m.size for m in difflib.SequenceMatcher(None, words(Z[n]["text"]), H[str(O2 / f"{n}__{k}.wav")], autojunk=False).get_matching_blocks()) / len(words(Z[n]["text"])); S = {k: {n: round(sc(n, k), 1) for n in Z if k == "said" or Z[n][k]} for k in ["said"] + [q.replace(":", "_") for q in WAYS]}; (O2 / ("last.json" if LAST else "choose.json" if "WAYS" not in os.environ else "choose_net.json")).write_text(json.dumps(dict(clips=Z, words=S), indent=1))
    for k, v in S.items(): print(f"{k:10s} words {np.mean(list(v.values())):5.1f}", "" if k == "said" else f"semitone {np.mean([Z[n][k][0] for n in v]):5.1f} seconds {np.mean([Z[n][k][1] for n in v]):.1f}", len(v), [round(q) for q in v.values()], flush=True)
