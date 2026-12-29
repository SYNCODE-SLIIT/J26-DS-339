"""How strongly should the beat finder believe that a tune starts on beat 1? Training songs, real hums and mild mistakes. python tools/check_first_beat.py
Tunes that do not start on beat 1 are shown apart, because HumTrans pieces were cut to start there more often than real tunes may."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import evidence_notes as N, gate_confidence_chords as G
from bpdr_sts import hum_tune as HT
WS = (.08, .2, .4, .7, 1.5); SRC = (N.R.parent / "source/bpdr_input/studio/beat_guess.py").read_text(encoding="utf-8")
assert SRC.count("+= .08") == 1
def one(k):
    from bpdr_sts import one_tune_data as D
    if not G.C._T: G.C._T.update(D.load_tunes())
    T = G.C._T["_".join(k.split("_")[1:3])]; out = []
    for w in WS:
        ns = {}; exec(compile(SRC.replace("+= .08", f"+= {w}"), "beat", "exec"), ns); HT._beat.guess_beat = ns["guess_beat"]
        out += [(k.split("_")[1], r[1], w, bool(T["on"][0] % 16 == 0), T["metre"][0], r[2]["rules"][0]) for r in G.one((k, ""))]
    return out
if __name__ == "__main__":
    G.SC[:] = ["as_recorded", "mild"]; ks = N.clips("train")[::2]
    with ProcessPoolExecutor(4, initializer=G.SC.__setitem__, initargs=(slice(None), ["as_recorded", "mild"])) as ex: L = [r for q in ex.map(one, ks, chunksize=3) for r in q]
    res = {}; rng = np.random.default_rng(1)
    for s in ("as_recorded", "mild"):
        for g, t in (("all", lambda r: True), ("starts on beat 1", lambda r: r[3]), ("does not", lambda r: not r[3]), ("3 beats a bar", lambda r: r[4] == 3)):
            q = [r for r in L if r[1] == s and t(r)]; res[f"{s}, {g}"] = dict(hums=len(q) // len(WS), **{str(w): round(100 * float(np.mean([r[5] for r in q if r[2] == w] or [0])), 1) for w in WS}); print(s, g, res[f"{s}, {g}"])
    (N.OUT / "first_beat_train.json").write_text(json.dumps(res, indent=1))
