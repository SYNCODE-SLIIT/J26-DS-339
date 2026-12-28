"""What would Pasan's older chord-variety rules remove from the current training songs? Read-only on the store.

python -m p5a.variety_check
"""
import json

import numpy as np

from .auto import STORE
from .config import RUNS

z = np.load(STORE / "index.npz")
y = np.load(STORE / "y.npy", mmap_mode="r")
off, src = z["off"], z["source"]


def look(v):
    """chords, chords holding at least 1% of the time, roots (same 1% rule), share of the most common chord, tonic-root share"""
    v = np.asarray(v)
    v = v[v >= 0]
    if not len(v):
        return 0, 0, 0, 1.0, 0
    n = np.bincount(v, minlength=84)
    r = n.reshape(12, 7).sum(1)
    t = max(2, 0.01 * len(v))
    return (n > 0).sum(), (n >= t).sum(), (r >= t).sum(), n.max() / len(v), int(n.argmax())


out = {}
for level, k in (("medium", 0), ("loose", 0), ("loose", 1), ("loose", 2)):
    w = z[level]
    w = w[src[w[:, 1]] == k]
    ids = np.unique(w[:, 1])
    S = np.array([look(y[off[i]:off[i + 1]]) for i in ids])
    W = np.array([look(y[a:min(a + 64, off[i + 1])]) for a, i in w])
    few, r4 = S[:, 0] < 4, S[:, 2] < 4
    rec = dict(songs=len(ids), windows=len(w), song_lt4_chords=int(few.sum()), song_lt4_lasting_chords=int((S[:, 1] < 4).sum()), song_lt4_lasting_roots=int(r4.sum()),
               song_lt3_lasting_roots=int((S[:, 2] < 3).sum()))
    for s in (0.5, 0.6, 0.7, 0.8):
        top, bad = S[:, 3] > s, (S[:, 3] > s) | (S[:, 1] < 4)
        rec[f"song_top>{s}"] = int(top.sum())
        rec[f"cut_lt4_lasting_or_top>{s}"] = int(bad.sum())
        rec[f"windows_lost@{s}"] = int(np.isin(w[:, 1], ids[bad]).sum())
        rec[f"window_top>{s}"] = round(float((W[:, 3] > s).mean()), 4)
    rec["window_1_chord"], rec["window_lt3"], rec["window_lt4"] = (round(float((W[:, 0] < n).mean()), 4) for n in (2, 3, 4))
    rec["median_top_share_song"], rec["median_chords_song"] = round(float(np.median(S[:, 3])), 3), float(np.median(S[:, 1]))
    rec["one-chord songs' chord is I or vi"] = round(float(np.isin(S[S[:, 3] > 0.5][:, 4], [0, 9 * 7 + 1]).mean()), 3)
    out[f"{level}/{['new', 'hook', 'old'][k]}"] = rec
    print(level, ["new", "hook", "old"][k], json.dumps(rec, indent=1))
(RUNS / "auto/variety_check.json").write_text(json.dumps(out, indent=1))
