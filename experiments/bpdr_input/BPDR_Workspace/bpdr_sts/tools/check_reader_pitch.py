"""Why is a found note not the right note? python tools/check_reader_pitch.py"""
import json
import numpy as np
import reader_data as RD, train_reader as T
from reader_notes import make
from bpdr_sts import hum_reader as H
from bpdr_sts.hum_tune import HumError, read_hum
N = make(); R = []
for k in N:
    if int(k.split("_")[1]) % 3 and k.split("_")[1] not in RD.songs("dev"): continue
    r = T.load(k); n = H.with_pitch(N[k]["bounds"], r["t"], r["f"], r["v"], r["e"]); on = np.array([q["on"] for q in n]); c = 69 + np.array([q["cents"] for q in n]) / 100
    try: s = np.array([q["midi"] for q in read_hum(n)["versions"]["song"]], float)
    except HumError: continue
    j = np.abs(r["T"][:, 0][:, None] - on[None]).argmin(1); ok = np.abs(r["T"][:, 0] - on[j]) <= .05; d = c[j][ok] - r["T"][ok, 2]; ds = s[j][ok] - r["T"][ok, 2]
    if len(d) < 5: continue
    m = np.median(d); wrap = lambda x: (x + 6) % 12 - 6; R.append((k, float(wrap(m)), float(np.mean(np.abs(d - m) < .5)), float(np.mean(np.abs(wrap(ds)) < .5)), float(np.mean(np.abs(ds - np.median(ds)) < .5)), float(np.std(d - m))))
sh = np.array([r[1] for r in R]); print(len(R), "recordings; notes with a right start"); print("right note, any octave", round(np.mean([r[3] for r in R]), 3), "| right after moving the whole tune", round(np.mean([r[4] for r in R]), 3), "| the same for the raw hummed pitch", round(np.mean([r[2] for r in R]), 3))
print("whole tune moved by (semitones, octave removed):", {b: int(n) for b, n in zip(*np.unique(np.round(sh), return_counts=True))}); print("within +-0.3 of the score", round(float(np.mean(np.abs(sh) < .3)), 2))
for w in RD.WHO: q = [r for r in R if r[0][:3] == w]; print(w, "moved by 1 semitone or more:", round(np.mean([abs(r[1]) >= .7 for r in q]), 2), "right as is", round(np.mean([r[3] for r in q]), 2), "after moving", round(np.mean([r[4] for r in q]), 2))
