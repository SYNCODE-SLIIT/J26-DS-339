"""Were the pilot's hum gains real? Rescored with the pitch of the written score (one shift per recording), and what the harmed notes are. python tools/steady_check.py"""
from steady_and_shape import *
from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_bipartite_matching as match
import reader_labels as L, collections
hit = lambda a, l: match(csr_matrix(((np.abs(a[:, None, 0] - l[None, :, 0]) <= .05) & (a[:, None, 2] == l[None, :, 2])).astype(int)), perm_type="row") >= 0
def written(k, lab):
    """published times, pitch of the score moved by one whole number of semitones for the recording (chosen on the labels, never on a reading)"""
    T = np.array(L.truth(k), float); S = {round(float(a), 3): p for a, _, p in T}; l = AR(lab); p = np.array([S.get(round(float(a), 3), np.nan) for a in l[:, 0]]); ok = np.isfinite(p); d = int(np.round(np.median(l[ok, 2] - p[ok]))); return np.c_[l[ok, :2], p[ok] + d], float(np.mean(p[ok] + d == l[ok, 2]))
def split(a, l):
    A, B = whole(a), l; o = np.maximum(0, np.minimum(A[:, None, 0] + A[:, None, 1], B[None, :, 0] + B[None, :, 1]) - np.maximum(A[:, None, 0], B[None, :, 0])); return 100 * ((o >= .3 * A[:, 1][:, None]) & (o >= .04)).sum(0).__ge__(2).mean(), 100 * (((o >= .4 * B[:, 1][None]).sum(1) >= 2)[:, None] & (o >= .4 * B[:, 1][None])).any(0).mean()
if __name__ == "__main__":
    Q = [{**json.loads((C / p.name).read_text()), **json.loads(p.read_text())} for p in sorted(D.glob("*.json"))]; rng = np.random.default_rng(0)
    from better_search import held
    for kind in ("hum", "sung", "new"):
        Z = [q for q in Q if q["kind"] == kind[:4].replace("new", "sung") and (kind != "new" or held(q["name"]))]; ls = {"tracker": [[whole(l) for l in (q["labels"][1:] if kind != "hum" else q["labels"])] for q in Z]}
        if kind == "hum":
            W_ = [written(q["name"].rsplit("_", 0)[0], q["labels"][0]) for q in Z]; ls["written score"] = [[w[0]] for w in W_]; print("label pitch = written score on", round(100 * np.mean([w[1] for w in W_]), 1), "% of notes")
        for how, LL in ls.items():
            who = [q["name"][:3] if kind == "hum" else q["name"] for q in Z]; P = sorted(set(who)); print("\n" + kind, "|", how, len(Z))
            for k in ("before", "ours", "steady + shape, our notes"):
                v = np.array([np.mean([f1(whole(q[k]), l) for l in l_]) for q, l_ in zip(Z, LL)]); b = np.array([np.mean([f1(whole(q["ours"]), l) for l in l_]) for q, l_ in zip(Z, LL)]); g = np.array([(v - b)[[w == p for w in who]].mean() for p in P]); s = np.mean([split(q[k], l_[0]) for q, l_ in zip(Z, LL)], 0); print(f"  {k:27s} {v.mean():5.1f} by person {g.mean():+.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)} split {s[0]:.0f}% joined {s[1]:.0f}%")
            why = collections.Counter(); up = 0
            for q, l_ in zip(Z, LL):
                l = l_[0]; A, B, T, N = whole(q["ours"]), whole(q["steady + shape, our notes"]), whole(q["inside"]), AR(q["inside"]); a, b = hit(A, l), hit(B, l); up += (b & ~a).sum()
                for i in np.flatnonzero(a & ~b):
                    s, _, p = l[i]; j = int(np.argmin(np.abs(T[:, 0] - s))); far = abs(T[j, 0] - s)
                    why["our model missed the start" if far > .15 else "our start 50-150 ms off" if far > .05 else "our pitch wrong, near border" if T[j, 2] != p and abs(abs(N[j, 2] - T[j, 2]) - .5) < .2 else "our pitch wrong" if T[j, 2] != p else "right in our notes, joined to the same pitch before" if j and T[j - 1, 2] == p else "right in our notes, other"] += 1
            print("  helped", up, "harmed", dict(why))
