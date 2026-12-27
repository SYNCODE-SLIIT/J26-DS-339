"""Test sounds from NUS-48E: real singing with a read middle, and another person singing the bit before and the missing bit. python tests/make_sounds.py OUTFOLDER"""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "bpdr_sts"; sys.path[:0] = [str(R / "src"), str(R / "tools"), str(R.parent / "tune_helper"), str(R.parent / "component1")]
import difflib, numpy as np, soundfile as sf
from tune_check import D, phones, sound
from tune_helper import find, join as J
O = Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True); sr = 22050; n = 0
def blocks(a, b): return {i + k: j + k for i, j, m in difflib.SequenceMatcher(None, [q[0] for q in a], [q[0] for q in b], autojunk=False).get_matching_blocks() for k in range(m)}
for w, s, o in (("MPUR", "03", "ZHIY"), ("NJAT", "15", "KENN"), ("JTAN", "15", "NJAT"), ("NJAT", "20", "JTAN"), ("MPUR", "05", "PMAR")):
    f = [D / a / k / f"{s}.wav" for a, k in ((w, "sing"), (w, "read"), (o, "sing"))]
    if not all(q.is_file() for q in f): continue
    X, A = [sound(q) for q in f], [phones(q.with_suffix(".txt")) for q in f]; r, h = blocks(A[0], A[1]), blocks(A[0], A[2]); both = [i for i in r if i in h]; t = lambda k, i: A[k][i][1]
    for i0 in both[:: max(1, len(both) // 30)]:
        i1 = next((i for i in both if t(0, i) - t(0, i0) > 6), None); i2 = next((i for i in both if i1 and t(1, r[i]) - t(1, r[i1]) > 3), None); i3 = next((i for i in both if i2 and t(0, i) - t(0, i2) > 5), None); il = next((i for i in both if i1 and t(0, i) > t(0, i1) - J.LEAD), None)
        if i3 is None or t(0, i1) - t(0, i0) > 8 or t(0, i3) - t(0, i2) > 7: continue
        if not (1 < t(2, h[i2]) - t(2, h[i1]) < 7 and 1.5 < t(2, h[i1]) - t(2, h[il]) < 4): continue
        c = lambda k, a, b: X[k][int(a * sr):int(b * sr)] / J.loud(X[k][int(a * sr):int(b * sr)]) * .1
        x = np.r_[c(0, t(0, i0), t(0, i1)), c(1, t(1, r[i1]), t(1, r[i2])), c(0, t(0, i2), t(0, i3))]; hum = c(2, t(2, h[il]) - .2, t(2, h[i2])); u = find.unclear(x, sr)["parts"]
        e = t(0, i1) - t(0, i0) + t(1, r[i2]) - t(1, r[i1])
        if len(u) == 1 and abs(u[0][1] - e) < 1 and len(x) < 19 * sr and J.join(x, tuple(u[0]), hum)["sound"] is not None: sf.write(O / "mixed.wav", np.clip(x, -1, 1), sr); sf.write(O / "hum.wav", np.clip(np.r_[hum, np.zeros(sr * 12)], -1, 1), sr); sf.write(O / "sung.wav", np.clip(c(0, t(0, i0), t(0, i0) + 10), -1, 1), sr); print(w, s, o, "true", round(t(0, i1) - t(0, i0), 1), "found", u); sys.exit()
sys.exit("no test sound found")
