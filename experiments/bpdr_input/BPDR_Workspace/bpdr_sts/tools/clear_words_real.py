"""How many words does the judge find when the person really sings them? The same phrases as clear_words.py. python tools/clear_words_real.py"""
from clear_words import *
T = json.loads((R / "results/clear_words/words.json").read_text()); O3 = R / "results/clear_words_real"; O3.mkdir(exist_ok=True); F = {}
for n in T:
    w, s = n.split("_"); a, b = phones(D / w / "read" / f"{s}.txt"), phones(D / w / "sing" / f"{s}.txt"); t0 = a[0][1]; k = next(k for k in range(len(a)) if k + 1 == len(a) or (a[k][2] - t0 > 5.5 and a[k + 1][1] - a[k][2] > .12)); M = [m for m in difflib.SequenceMatcher(None, [q[0] for q in a], [q[0] for q in b], autojunk=False).get_matching_blocks() if m.a <= k and m.size]; j = min(len(b) - 1, M[-1].b + min(M[-1].size - 1, k - M[-1].a)); y = sound(D / w / "sing" / f"{s}.wav")[int(max(0, b[0][1] - .2) * 22050): int((b[j][2] + .2) * 22050)][: 25 * 22050]; sf.write(O3 / f"{n}.wav", y, 22050); F[n] = str(O3 / f"{n}.wav")
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as E: H = dict(E.map(say, F.values()))
    v = [100 * sum(m.size for m in difflib.SequenceMatcher(None, T[n]["said"].split(), H[F[n]], autojunk=False).get_matching_blocks()) / len(T[n]["said"].split()) for n in T]; print("real singing: words found", round(np.mean(v), 1), [round(q) for q in v], "| ours on the same phrases", round(np.mean([t["old.25"] for t in T.values()]), 1))
