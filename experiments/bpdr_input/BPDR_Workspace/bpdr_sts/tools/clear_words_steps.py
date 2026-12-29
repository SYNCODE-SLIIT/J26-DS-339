"""Which step loses the words? One thing is changed at a time, on the 12 choosing sentences of clear_words2.py. python tools/clear_words_steps.py"""
from clear_words2 import *
import soundfile as sf
S = ["together", "own_same", "flat_same", "tune_same", "own_tunetime", "flat_tunetime", "tune_tunetime", "whole_same"]
def steps(a):
    import pyworld as pw; from tune_helper import better as B
    n, hum = a; x = sf.read(O2 / f"{n}__said.wav")[0]; w, V = B.plan(x, sound(hum)[: 10 * 22050]); v = V[0]; z = w.voice; mid = 69 + 12 * np.log2(w.median_hz / 440); e = len(x) / 22050; syl = v["syl"][: len(w.syl)]; own = [mid + 12 * np.log2(max(60, np.median(z[2][(z[1] >= s["v0"]) & (z[1] <= s["v1"]) & (z[2] > 0)]) if ((z[1] >= s["v0"]) & (z[1] <= s["v1"]) & (z[2] > 0)).any() else w.median_hz) / w.median_hz) for s in w.syl]; put = lambda k, y: sf.write(O2 / f"{n}__s_{k}.wav", B.finish(y), 22050)
    put("together", pw.synthesize(z[2], z[3], z[4], 22050, 5.)); t = np.arange(len(z[2])) * .005; v0 = np.array([s["v0"] for s in w.syl]); put("whole_same", pw.synthesize(np.where(z[2] > 0, 440 * 2 ** ((np.array([q["midi"] for q in v["notes"]][: len(v0)])[np.clip(np.searchsorted(v0 - .05, t, "right") - 1, 0, min(len(v0), len(v["notes"])) - 1)] - 69) / 12), 0.), z[3], z[4], 22050, 5.))
    same = lambda M: [dict(onset_s=s["v0"], duration_s=(v0[i + 1] - s["v0"]) if i + 1 < len(v0) and v0[i + 1] - s["off"] < .12 else s["off"] - s["v0"] + .05, midi=M[i], steps=[]) for i, s in enumerate(w.syl[: len(M)])]
    T = [q["midi"] for q in v["notes"]][: len(w.syl)]; r = lambda notes, total: B.M.sing(w.x, 22050, w.t, w.f0, w.voiced, w.syl[: len(notes)], notes, total, w.voice)
    put("own_same", r(same(own), e)); put("flat_same", r(same([mid] * len(own)), e)); put("tune_same", r(same(T), e))
    N = v["notes"][: len(w.syl)]
    for k, M in (("own", own), ("flat", [mid] * len(own)), ("tune", T)): put(k + "_tunetime", r([dict(q, midi=m, steps=[] if k != "tune" else q["steps"]) for q, m in zip(N, M)], v["total"]))
    return n, len(w.syl), len(B.heard(sound(hum)[: 10 * 22050]))
if __name__ == "__main__":
    import reader_data as RD, reader_labels as LB
    J = json.loads((O2 / "choose.json").read_text())["clips"]; K = [k for k in RD.ready("train") if LB.audio(k)]; K = [K[i] for i in np.random.default_rng(4).permutation(len(K))][:12]
    with ProcessPoolExecutor(3) as E: I = list(E.map(steps, [(n, str(LB.audio(k))) for n, k in zip(J, K)]))
    F = [str(O2 / f"{n}__s_{k}.wav") for n in J for k in S]
    with ProcessPoolExecutor(2) as E: H = dict(E.map(say, F, chunksize=4))
    def vowels(t): return sum(max(1, len(re.findall(r"[aeiouy]+", re.sub(r"e$", "", q)))) for q in words(t))
    print("syllables found / about right / hum notes:", [(i[1], vowels(J[i[0]]["text"]), i[2]) for i in I])
    for k in S: v = [100 * sum(m.size for m in difflib.SequenceMatcher(None, words(J[n]["text"]), H[str(O2 / f"{n}__s_{k}.wav")], autojunk=False).get_matching_blocks()) / len(words(J[n]["text"])) for n in J]; print(f"{k:14s} {np.mean(v):5.1f}", [round(q) for q in v])
