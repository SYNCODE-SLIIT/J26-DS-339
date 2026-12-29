"""Practice hums, all controls, scored with two sets of start times made in different ways (published corrected times; librosa-supported times)."""
from hum_hand_over import *
import zipfile
from reader_ceiling import f1
from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
Z = zipfile.ZipFile(R.parent / "datasets/humtrans_labels_gupta/corrected_onsets_using_librosa/train.zip"); hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0
def second(k, end):
    from bpdr_sts.decomposition import extract_f0_independent
    on = np.array(Z.read(f"TRAIN/{k}.txt").split(), float); x, sr = sf.read(L.audio(k), dtype="float32", always_2d=True); t, f, v = extract_f0_independent(x[: int(end * sr), int(np.argmax((x ** 2).mean(0)))], sr)[:3]; out = []
    for a, b in zip(on, np.r_[on[1:], on[-1] + .5]):
        m = (t > a + .2 * (b - a)) & (t < b - .2 * (b - a)) & np.asarray(v, bool) & (np.nan_to_num(f) > 0)
        if a < end - .1 and m.sum() >= 2: out.append([a, b - a, float(np.round(np.median(69 + 12 * np.log2(f[m] / 440))))])
    return np.array(out).reshape(-1, 3)
K = keys(); C = {k: json.loads((O / k / "controls.json").read_text()) for k in K}; REP = {k: json.loads((O / k / "component1_report.json").read_text()) for k in K}; A = {k: np.array(json.loads((O / k / "row.json").read_text())["labels"]).reshape(-1, 3) for k in K}; B = {k: second(k, min(20, REP[k]["seconds"])) for k in K}
dd = [np.min(np.abs(A[k][:, None, 0] - B[k][None, :, 0]), 1) for k in K]; print("the two label sets: starts within 50 ms", round(100 * np.mean(np.concatenate(dd) <= .05)), "%, median distance", round(1000 * np.median(np.concatenate(dd))), "ms")
for k in K: C[k]["component, singing left alone"] = C[k]["before"] if REP[k]["voice"] == "singing" else C[k]["component"]
rng = np.random.default_rng(0); ix = rng.integers(0, len(K), (4000, len(K))); ci = lambda d: np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1)
for name, Y in (("PUBLISHED TIMES", A), ("LIBROSA TIMES", B)):
    F = {w: np.array([f1(np.array(C[k][w]).reshape(-1, 3), Y[k]) for k in K]) for w in C[K[0]]}; print("==", name)
    for w, v in F.items(): d = v - F["before"]; h = [hit(np.array(C[k][w]).reshape(-1, 3), Y[k]) for k in K]; g = [hit(np.array(C[k]["before"]).reshape(-1, 3), Y[k]) for k in K]; print(f"{w:32s} {v.mean():5.1f} gain {d.mean():+.1f}", ci(d), "up/down", (d > 0).sum(), (d < 0).sum(), "helped/harmed", sum((p & ~q).sum() for p, q in zip(h, g)), sum((q & ~p).sum() for p, q in zip(h, g)))
    for w in ("no_loop", "wrong_places"): d = F["component"] - F[w]; print("   component minus", w, round(d.mean(), 1), ci(d))
