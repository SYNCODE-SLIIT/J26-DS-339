"""Shared by the two-try checks: line up two tries, and make a try worse."""
import numpy as np

def line_up(a, b, u, v):
    """best matching of two note rows by pitch and by length to the next note; a, b centred pitches"""
    n, m = len(a), len(b); C = np.full((n + 1, m + 1), 1e9); C[0] = np.arange(m + 1) * 1.2; C[:, 0] = np.arange(n + 1) * 1.2; W = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            o = (C[i - 1, j - 1] + min(2.5, abs(a[i - 1] - b[j - 1])) + .5 * min(2, abs(np.log(u[i - 1] / v[j - 1]))), C[i - 1, j] + 1.2, C[i, j - 1] + 1.2); q = int(np.argmin(o)); C[i, j] = o[q]; W[i, j] = q
    i, j, out = n, m, []
    while i and j:
        q = W[i, j]
        if q == 0: out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif q == 1: i -= 1
        else: j -= 1
    return out[::-1], C[n, m]

def bad(r, i):
    import note_repair_eval as E
    sd, dr = E.SCEN["bad"][:2]; q = np.random.default_rng([339, i, *r["k"].encode()]); n = r["notes"]; u = np.array([x["on"] for x in n]) / n[-1]["off"]; return [dict(x, cents=x["cents"] + float(e)) for x, e in zip(n, q.normal(0, sd, len(n)) + q.choice([-1, 1]) * dr * (u - .5))]
