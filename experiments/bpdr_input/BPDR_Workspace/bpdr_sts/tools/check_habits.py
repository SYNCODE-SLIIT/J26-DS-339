"""Before training the Teacher: are repeated mistakes personal, and how much can a second try give at most? python tools/check_habits.py  (no training; training songs only)"""
import collections, itertools, json, pickle, sys
import numpy as np
from bpdr_sts.full_speed import full_speed; full_speed()
import reader_data as RD, train_key as TK
from bpdr_sts.note_repair import RepairConfig, decode_notes
from pilot_takes_parts import line_up, bad
R = {r["k"]: r for r in TK.prepare()}; rng = np.random.default_rng(0); out = {}
def err(r):
    T = r["T"]; on = np.array([n["on"] for n in r["notes"]]); c = 69 + np.array([n["cents"] for n in r["notes"]]) / 100; j = np.abs(T[:, 0][:, None] - on[None]).argmin(1); e = np.where(np.abs(T[:, 0] - on[j]) < .1, c[j] - T[:, 2], np.nan); return e - np.nanmedian(e)
E = {k: err(r) for k, r in R.items()}; tune = collections.defaultdict(list)
for k in R: tune[tuple(k.split("_")[1:3])].append(k)
rows = {"same person": [], "other person": []}
for t, ks in tune.items():
    for a, b in itertools.permutations(ks, 2):
        if len(E[a]) == len(E[b]) and np.array_equal(R[a]["T"][:, 2] - R[a]["T"][0, 2], R[b]["T"][:, 2] - R[b]["T"][0, 2]): m = np.isfinite(E[a]) & np.isfinite(E[b]); rows["same person" if a[:3] == b[:3] else "other person"].append((t[0], E[a][m], E[b][m]))
for n, q in rows.items():
    a, b = (np.concatenate([r[i] for r in q]) for i in (1, 2)); w = np.abs(a) > .5; v = np.abs(b) > .5; same = np.abs(a - b) < .5; so = np.array([r[0] for r in q]); u = np.unique(so); X = np.array([[sum(((abs(r[1]) > .5) & (abs(r[2]) > .5)).sum() for r in q if r[0] == s), sum((abs(r[1]) > .5).sum() for r in q if r[0] == s)] for s in u]); i = rng.integers(0, len(u), (2000, len(u))); z = X[i].sum(1)
    out[n] = dict(pairs=len(q), notes=len(a), wrong_again=round(100 * v[w].mean(), 1), interval=(100 * np.percentile(z[:, 0] / z[:, 1], [2.5, 97.5])).round(1).tolist(), wrong_after_right=round(100 * v[~w].mean(), 1), same_wrong_note=round(100 * (v & same)[w].mean(), 1), size_correlation=round(float(np.corrcoef(np.clip(a, -3, 3), np.clip(b, -3, 3))[0, 1]), 2)); print(n, out[n])
# most that two tries can give
g = collections.defaultdict(list)
for k in R: g[tuple(k.split("_")[:3])].append(k)
def ok(r, midi):
    T = r["T"]; on = np.array([x["on"] for x in r["notes"]]); j = np.abs(T[:, 0][:, None] - on[None]).argmin(1); m = np.abs(T[:, 0] - on[j]) < .1; e = np.round(midi[j] - T[:, 2]).astype(int); s = collections.Counter(e[m]).most_common(1)[0][0]; return np.where(m, e == s, np.nan)
for kind in ("real", "bad"):
    S = collections.defaultdict(list); hard = []
    for ks in g.values():
        if len(ks) < 2: continue
        A, B = (R[k] if kind == "real" else dict(R[k], notes=bad(R[k], i)) for i, k in enumerate(sorted(ks)[:2], 1)); f = lambda r: (np.array([x["cents"] for x in r["notes"]]), np.array([x["on"] for x in r["notes"]]), np.array([x["off"] - x["on"] for x in r["notes"]]))
        if len(A["T"]) != len(B["T"]): continue
        (a, oa, da), (b, ob, db) = f(A), f(B); io = lambda o, d: np.maximum(.05, np.r_[np.diff(o), d[-1]]); best = min(((*line_up(a / 100 - np.median(a) / 100, b / 100 - np.median(b) / 100 + s, io(oa, da), io(ob, db))[::-1],) for s in np.arange(-6, 6.1, .5)), key=lambda q: q[0]); i, j = np.array(best[1]).T if len(best[1]) > 4 else (None, None)
        if i is None: continue
        d = b[j] - a[i]; mix = a.copy(); mix[i] = (a[i] + b[j] - np.median(d)) / 2; D = lambda c, d, o, cfg=RepairConfig(): decode_notes(c, d, cfg, onsets_s=o); one = D(a, da, oa); y1 = ok(A, 69 + one["semitones"]); y2 = ok(B, 69 + D(b, db, ob)["semitones"]); m = np.isfinite(y1) & np.isfinite(y2)
        if m.sum() < 5: continue
        for n, y in (("one try", y1), ("average", ok(A, 69 + D(mix, da, oa)["semitones"])), ("joint reading", ok(A, 69 + D(mix, da, oa, RepairConfig(sigma_abs_cents=50, sigma_rel_cents=42))["semitones"])), ("best possible (either try right)", np.maximum(y1, y2))): S[n].append(np.nanmean(y[m]))
        hard.append(one["key_probability"])
    h = np.array(hard); low = h <= np.quantile(h, .33); out[kind] = {n: [round(100 * float(np.mean(v)), 1), round(100 * float(np.array(v)[low].mean()), 1)] for n, v in S.items()}; print(kind, len(h), "pairs [all, the third with the least sure key]", out[kind])
(RD.R / "results/reader/check_habits.json").write_text(json.dumps(out, indent=1))
