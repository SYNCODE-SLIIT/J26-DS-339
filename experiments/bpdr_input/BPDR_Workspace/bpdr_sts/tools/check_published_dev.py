"""Left-out singers scored in the published way (see published_score.py). python tools/check_published_dev.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import reader_data as RD, reader_labels as L

def one(a):
    k, bounds = a; import train_reader as T; from bpdr_sts import hum_reader as H; from bpdr_sts.hum_tune import HumError, hum_notes, read_hum; from published_score import score
    r = T.load(k); Y = L.truth(k); o = dict(k=k, steady=L.steady(k))
    for n, N in (("rules", hum_notes(r["t"], r["f"], r["v"], r["e"])), ("model", H.with_pitch(bounds, r["t"], r["f"], r["v"], r["e"]))):
        on = np.array([x["on"] for x in N]); c = np.array([69 + x["cents"] / 100 for x in N]); o[n + " nearest note"] = score(Y, on, np.round(c))
        try: o[n + " in key"] = score(Y, on, np.array([q["midi"] for q in read_hum(N)["versions"]["song"]]))
        except HumError: o[n + " in key"] = (0., 0.)
    return o

if __name__ == "__main__":
    import reader_notes; B = {k: v["bounds"] for k, v in reader_notes.make("loso").items()}; dev = RD.ready("dev"); tr = [k for w in RD.WHO for k in [q for q in RD.ready("train") if q[:3] == w][::6]]; ks = [k for k in dev + tr if k in B and L.truth(k) is not None]
    with ProcessPoolExecutor(4) as e: O = list(e.map(one, [(k, B[k]) for k in ks], chunksize=8))
    (RD.R / "results/reader/published_dev.json").write_text(json.dumps(O)); D = set(dev)
    for nm, q in (("new singer + new song", [o for o in O if o["k"] in D]), ("  labels that follow the score", [o for o in O if o["k"] in D and o["steady"]]), ("new singer, song heard", [o for o in O if o["k"] not in D])):
        print(nm, len(q)); [print("   ", m, "exact / any octave", (100 * np.mean([o[m] for o in q], 0)).round(1)) for m in ("rules nearest note", "rules in key", "model nearest note", "model in key")]
