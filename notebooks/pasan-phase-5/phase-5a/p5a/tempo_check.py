"""How fast do chords change, does tempo decide it, and would one chord per half bar or bar help? No training.  python -m p5a.tempo_check
Idea from Pasan's second listening test (1 Jan 2027). Writes runs/auto/tempo_check.json."""
import json
import pickle

import numpy as np

from .auto import AUTO
from .config import HOOKTHEORY, RUNS
from .metrics import bootstrap
from .sources import load_hooktheory
from .suggest import load

EDGES = [0, 80, 100, 120, 140, 1e9]
NAMES = ["under 80", "80-100", "100-120", "120-140", "over 140"]
UNITS = (1, 2, 4, 8)


def unit_ids(pos, u):
    """Group number per beat for units of u beats, counted from beat 1 (4/4)."""
    bar = np.cumsum(pos == 0)
    return bar * 2 + pos // 2 if u == 2 else bar if u == 4 else (bar + 1) // 2 if u == 8 else np.arange(len(pos))


def most(y, g):
    """Share of labelled beats that keep their chord if every unit has only its most common chord."""
    ok, hit = y >= 0, 0
    y, g = y[ok], g[ok]
    cut = np.flatnonzero(np.diff(g)) + 1
    for c in np.split(y, cut):
        hit += np.bincount(c).max()
    return hit / len(y)


def describe(c, pos, bpm):
    ok = (c[1:] >= 0) & (c[:-1] >= 0)
    ch = ok & (c[1:] != c[:-1])
    p = pos[1:][ch]
    n = max(ok.sum(), 1)
    return dict(bpm=bpm, per_bar=4 * ch.sum() / n, per_10s=ch.sum() / n * bpm / 6, b1=np.mean(p == 0) if len(p) else np.nan, b3=np.mean(p == 2) if len(p) else np.nan,
                **{f"u{u}": most(c, unit_ids(pos, u)) for u in UNITS[1:]})


def table(R):
    b = np.digitize([r["bpm"] for r in R], EDGES) - 1
    out = {}
    for i, n in list(enumerate(NAMES)) + [(None, "all")]:
        r = [x for x, k in zip(R, b) if i is None or k == i]
        if r:
            out[n] = dict(songs=len(r), **{k: round(float(np.nanmean([x[k] for x in r])), 3) for k in r[0] if k != "bpm"})
    return out


def rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def whole(y, m):
    return len(y) and (m == 4).all()


if __name__ == "__main__":
    out, show = {}, lambda t, d: [print("\n" + t)] + [print(f"  {k:10s}", v) for k, v in d.items()]
    raw, H = json.loads(HOOKTHEORY.read_text()), []
    for h in load_hooktheory():
        a = raw[h["id"]]["alignment"].get("refined") or raw[h["id"]]["alignment"].get("user")
        if a and whole(h["chord_abs"], h["meter"]) and (h["chord_abs"] >= 0).mean() > .9 and len(h["pos"]) >= 16:
            H.append(describe(h["chord_abs"], h["pos"], 60 * (a["beats"][-1] - a["beats"][0]) / (a["times"][-1] - a["times"][0])))
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    N = [describe(s["chord_abs"], s["pos"], float(s["stats"]["bpm"])) for s in S.values() if (s["meter"] == 4).mean() > .95 and (s["chord_abs"] >= 0).mean() > .9]
    for n, R in (("human chords (Hooktheory sections)", H), ("extracted songs", N)):
        out[n] = table(R)
        show(n, out[n])
        t = np.log([r["bpm"] for r in R])
        for k in ("per_bar", "per_10s", "u2", "u4"):
            v = np.array([r[k] for r in R])
            out[n][f"rank correlation tempo / {k}"] = round(float(np.corrcoef(rank(t), rank(v))[0, 1]), 3)
            print("  rank correlation of tempo with", k, out[n][f"rank correlation tempo / {k}"])

    # Saved predictions, one chord per unit: log-probabilities added inside the unit.
    best = None
    for kind, voice in (("normal key", False), ("singing only", True)):
        for t in ("val", "test"):
            Q, E = load(t, voice)
            R = {u: [] for u in UNITS}
            bpm = np.array([S[e["id"]]["stats"]["bpm"] for e in E])
            for q, e in zip(Q, E):
                l, four = np.log(q + 1e-9), e["meter"] == 4
                for u in UNITS:
                    g = np.unique(unit_ids(e["pos"], u), return_inverse=True)[1]
                    a = np.zeros((g.max() + 1, 84))
                    np.add.at(a, g, l)
                    p = np.where(four, a[g].argmax(1), q.argmax(1))
                    R[u].append(dict(hit=float((p == e["y"])[e["eval"]].sum()), n=float(e["eval"].sum())))
            acc = lambda u, I: 100 * sum(R[u][i]["hit"] for i in I) / sum(R[u][i]["n"] for i in I)
            b, d = np.digitize(bpm, EDGES) - 1, {}
            for i, n in list(enumerate(NAMES)) + [(None, "all")]:
                I = [j for j in range(len(E)) if i is None or b[j] == i]
                d[n] = dict(songs=len(I), **{f"{u} beats": round(acc(u, I), 2) for u in UNITS})
            if t == "val":
                best = {i: max(UNITS, key=lambda u: acc(u, np.flatnonzero(b == i))) for i in range(5) if (b == i).any()}
            A = [R[best[k]][j] for j, k in enumerate(b)]
            d["unit by tempo (chosen on validation)"] = dict(units={NAMES[i]: u for i, u in best.items()}, exact=round(100 * sum(a["hit"] for a in A) / sum(a["n"] for a in A), 2),
                                                             minus_beats=[round(100 * float(v), 2) for v in bootstrap(A, R[1])])
            for u in UNITS[1:]:
                d["all"][f"{u} minus 1"] = [round(100 * float(v), 2) for v in bootstrap(R[u], R[1])]
            d["best unit per song, if it were known"] = round(100 * sum(max(R[u][j]["hit"] for u in UNITS) for j in range(len(E))) / sum(r["n"] for r in R[1]), 2)
            out[f"{kind}, {t}"] = d
            show(f"predictions, {kind}, {t}", {k: v for k, v in d.items()})
    (RUNS / "auto/tempo_check.json").write_text(json.dumps(out, indent=1))
