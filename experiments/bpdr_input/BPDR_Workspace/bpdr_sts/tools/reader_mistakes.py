"""Which mistakes does Vishwa's fixed reader make on untouched recordings? (development data, description only)"""
import json, numpy as np
from reader_ceiling import O
C = dict(right=0, start_early=0, start_late=0, repeated_not_split=0, wrong_semitone=0, not_read=0); D = []; extra = tot = 0
for p in sorted(O.glob("voc_*.json")):
    r = json.loads(p.read_text()); L = np.array(r["labels"][0]); a = np.array(r["read"]["original"]).reshape(-1, 3); best = max((r["tune"], 0.), key=lambda s: sum(np.any((np.abs(a[:, 0] - l[0]) < .05) & (a[:, 2] == round(l[2] + s))) for l in L)); T = np.round(L[:, 2] + best); tot += len(a); used = set()
    for i, (s, l, _) in enumerate(L):
        j = np.flatnonzero((a[:, 2] == T[i]) & (np.abs(a[:, 0] - s) < .25)); over = (a[:, 0] < s + l * .7) & (a[:, 0] + a[:, 1] > s + l * .3)
        if len(j):
            j = j[np.argmin(np.abs(a[j, 0] - s))]; d = a[j, 0] - s; D.append(1000 * d); used.add(int(j)); C["right" if abs(d) <= .05 else "start_early" if d < 0 else "start_late"] += 1
        elif i and T[i - 1] == T[i] and np.any(over & (a[:, 2] == T[i])): C["repeated_not_split"] += 1
        elif over.any(): C["wrong_semitone"] += 1
        else: C["not_read"] += 1
    extra += len(a) - len(used)
n = sum(C.values()); print(n, "human notes;", {k: f"{100 * v / n:.0f}%" for k, v in C.items()}, "| notes read", tot, "of which not matched", extra); print("start error ms, 10/25/50/75/90%:", np.percentile(D, [10, 25, 50, 75, 90]).round())
