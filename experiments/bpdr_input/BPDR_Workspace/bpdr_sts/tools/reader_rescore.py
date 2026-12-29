"""Same saved readings, one fixed label grid for each version: sung pitch (0) for versions that keep the pitch, standard pitch for retuned ones."""
from reader_shape import *
import csv
def table(prefix="shape_"):
    who = {int(r["track_id"]): r["singer_id"] for r in csv.DictReader(open(VOC / "vocadito_metadata.csv"))}; Q = [json.loads(p.read_text()) for p in sorted(O.glob(prefix + "*.json"))]; g = np.array([who[r["n"]] for r in Q]); u = np.unique(g); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); by = lambda v: np.array([np.asarray(v)[g == q].mean() for q in u])
    def sc(r, k, L): a = np.array(r["read"][k]).reshape(-1, 3); add = r["tune"] if k.startswith("pitch flat") else 0.; return np.mean([f1(a, np.c_[np.array(l)[:, :2], np.round(np.array(l)[:, 2] + add)]) for l in L])
    for k in Q[0]["read"]:
        two = k.endswith("list 1"); ls = lambda r: r["labels"][1:] if two else r["labels"]; v, b = by([sc(r, k, ls(r)) for r in Q]), by([sc(r, "original", ls(r)) for r in Q]); d = v - b; h = w = 0
        for r in Q:
            for l in ls(r): A, B = hits(r, r["read"]["original"], l, 0.), hits(r, r["read"][k], l, r["tune"] if k.startswith("pitch flat") else 0.); h += (B & ~A).sum(); w += (A & ~B).sum()
        print(f"{k:26s} start+pitch {v.mean():5.1f} gain {d.mean():+5.1f}", np.percentile(d[ix].mean(1), [2.5, 97.5]).round(1), f"singers up/down {(d > 0).sum()}/{(d < 0).sum()}  helped/harmed {h}/{w} = {h / max(w, 1):.1f}")
if __name__ == "__main__": table()
