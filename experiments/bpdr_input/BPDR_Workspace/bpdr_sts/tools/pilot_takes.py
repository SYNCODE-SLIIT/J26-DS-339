"""Pilot, no training: does a second take of the same tune by the same person help to find the tune they meant? python tools/pilot_takes.py
The takes are lined up with each other only (never with the labels). Labels are used only for scoring. Notes come from the note finder that never heard the singer."""
import collections, json, pickle
import numpy as np
import reader_data as RD, train_key as TK
from bpdr_sts.hum_tune import HumError
from bpdr_sts.note_repair import decode_notes
from bpdr_sts.full_speed import full_speed; full_speed()
R = {r["k"]: r for r in TK.prepare()}; g = collections.defaultdict(list)
for k in R: g[tuple(k.split("_")[:3])].append(k)
pairs = [sorted(v)[:2] for v in g.values() if len(v) > 1]; rng = np.random.default_rng(0)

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

def read(c, d, on): return 69 + decode_notes(c, d, onsets_s=on)["semitones"]
def right(r, midi, on):
    T = r["T"]; j = np.abs(T[:, 0][:, None] - on[None]).argmin(1); ok = np.abs(T[:, 0] - on[j]) < .1; e = midi[j[ok]] - T[ok, 2]; s = collections.Counter(np.round(e).astype(int)).most_common(1)[0][0]; return np.round(e).astype(int) == s, np.flatnonzero(ok), j[ok]
res = {}
for kind in ("real", "bad"):
    rows = []
    for ka, kb in pairs:
        A, B = R[ka], R[kb]; na, nb = (A["notes"], B["notes"]) if kind == "real" else (bad(A, 1), bad(B, 2)); f = lambda n: (np.array([x["cents"] for x in n]), np.array([x["on"] for x in n]), np.array([x["off"] - x["on"] for x in n])); a, oa, da = f(na); b, ob, db = f(nb); io = lambda o, d: np.maximum(.05, np.r_[np.diff(o), d[-1]]); best = None
        for s in np.arange(-6, 6.1, .5):                                # the second take may be in another key
            M, c = line_up(a / 100 - np.median(a) / 100, b / 100 - np.median(b) / 100 + s, io(oa, da), io(ob, db)); best = (c, s, M) if best is None or c < best[0] else best
        M = best[2]
        if len(M) < 5: continue
        i, j = np.array(M).T; d = b[j] - a[i]; mix = a.copy(); mix[i] = (a[i] + b[j] - np.median(d)) / 2; apart = np.zeros(len(a)) + np.nan; apart[i] = np.abs(d - np.median(d))
        try: y1, t, q = right(A, read(a, da, oa), oa); y2 = right(A, read(mix, da, oa), oa)[0]
        except (HumError, ValueError, IndexError): continue
        rows.append((ka.split("_")[1], y1, y2, apart[q]))
    so = np.array([r[0] for r in rows]); u = np.unique(so); d = np.array([r[2].mean() - r[1].mean() for r in rows]); S = np.array([d[so == x].sum() for x in u]); C = np.array([(so == x).sum() for x in u]); p = rng.integers(0, len(u), (4000, len(u))); y1, y2, ap = (np.concatenate([r[i] for r in rows]) for i in (1, 2, 3)); ok = np.isfinite(ap); cut = 50 if kind == "real" else 100
    res[kind] = dict(pairs=len(rows), songs=len(u), one_take=round(100 * np.mean([r[1].mean() for r in rows]), 1), two_takes=round(100 * np.mean([r[2].mean() for r in rows]), 1), gain=(100 * np.r_[d.mean(), np.percentile(S[p].sum(1) / C[p].sum(1), [2.5, 97.5])]).round(1).tolist(), right_when_takes_agree=round(100 * y2[ok & (ap < cut)].mean(), 1), right_when_they_do_not=round(100 * y2[ok & (ap >= cut)].mean(), 1), share_not_agreeing=round(100 * (ap[ok] >= cut).mean(), 1)); print(kind, res[kind])
Z = [{r["k"]: r for f in range(6) for r in pickle.loads((TK.OUT / f"test_{f}{s}.pkl").read_bytes()) if r["kind"] == "real"} for s in (0, 1, 2)]; P = {k: np.mean([z[k]["chance"] for z in Z], 0) for k in Z[0]}; T = [v for v in pairs if v[0] in P and v[1] in P]; roll = lambda p, s: np.concatenate([np.roll(p[:12], s), np.roll(p[12:], s)]); o = []
for a, b in T:
    m = int(np.round(np.median([x["cents"] for x in R[a]["notes"]]) / 100 - np.median([x["cents"] for x in R[b]["notes"]]) / 100)); best = max((roll(P[b], (m + s) % 12) for s in (-1, 0, 1)), key=lambda q: float((q * P[a]).sum())); c = P[a] * best; c = np.sqrt(c); c /= c.sum(); y = Z[0][a]["y"]; o.append((y[P[a].argmax()] > 0, y[c.argmax()] > 0))
o = np.array(o, float); res["key"] = dict(pairs=len(o), one_take=round(100 * o[:, 0].mean(), 1), two_takes=round(100 * o[:, 1].mean(), 1)); print("key", res["key"]); (RD.R / "results/reader/pilot_takes.json").write_text(json.dumps(res, indent=1))
