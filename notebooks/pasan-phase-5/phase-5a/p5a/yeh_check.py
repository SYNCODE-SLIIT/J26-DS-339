"""Scores J_ft (R04, first training stage) on held-out Hooktheory the way Yeh et al. 2020 score: one of 48 triads per half bar.
Also shows how much the same melody notes leave open: the best possible score when a half bar's chord is looked up from its notes.

python -m p5a.yeh_check
"""
import sys

import numpy as np

sys.argv = ["paper_check", "hook"]
src = open(__file__.replace("yeh_check", "paper_check")).read().rsplit("main()", 1)[0]
exec(compile(src.replace("from .", "from p5a."), "paper_check", "exec"))
TRI = np.array([(c // 7) * 4 + [0, 1, 0, 2, 2, 3, 0][c % 7] for c in range(84)])  # maj, min, dim, aug; sevenths and sus reduced
S = songs()
q, _ = pooled(corpus(S), "_joint")
p, y = [], []
for a, s in zip(q, S):
    for u in np.flatnonzero((s["pos"] == 0) | ((s["meter"] == 4) & (s["pos"] == 2))):
        v = u + (2 if s["meter"][u] == 4 else 3)
        m = s["eval"][u:v]
        if len(m) and m.all():
            z = np.log(np.stack([a[u:v][:, TRI == k].sum(1) for k in range(48)], 1) + 1e-9).sum(0)
            p.append(z.argmax()), y.append(np.bincount(TRI[s["y"][u:v]]).argmax())
p, y = np.array(p), np.array(y)
print("half bars", len(y), "| 48 triads", round((p == y).mean(), 4), "| always most common", round(np.bincount(y).max() / len(y), 4))
top = np.bincount(y, minlength=48) / len(y)
print("I+IV+V share", round(top[[0, 20, 28]].sum(), 3), " I,IV,V,vi", top[[0, 20, 28, 37]].round(3))
