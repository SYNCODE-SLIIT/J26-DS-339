"""Reads GAME's csv as notes like ours."""
import csv
import numpy as np
def read(p, h):
    out = []
    for r in csv.DictReader(open(p, encoding="utf8")):
        a, b, m = float(r["onset"]), float(r["offset"]), float(r["pitch"]); i, j = np.searchsorted(h["t"], [a, b]); out.append(dict(on=a, off=b, cents=100 * (m - 69), db=float(np.max(h["e"][i:max(j, i + 1)])) if i < len(h["e"]) else -60.))
    return [n for n in out if n["off"] > n["on"]]
