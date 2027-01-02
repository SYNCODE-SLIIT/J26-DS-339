"""How close is each version to real songs in musical terms, beyond exact accuracy? No training.  python -m p5a.musical
All versions use the normal key and the same songs, so only the chords differ. Writes runs/auto/musical.json.

Score of a measure = 100 * smaller / larger of (version, real songs), so 100 = same as real songs, whether above or below.
A group's score is the plain average of its measures and the total is the plain average of the groups. Measures and groups were fixed before running.
Function: T = I, IIIm, VIm; PD = II, IV; D = V, VII and major III (the V of the relative minor); the rest = other."""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import suggest as sg
from .auto import AUTO
from .config import RUNS
from .harmony import FAMILY_PCS
from .structure import SCFG, bars, similar, structured
from .suggest import load, moves
from .tempo_structure import cost
from .theory_check import CT

ROOT, FAM = np.arange(84) // 7, np.arange(84) % 7
MINOR = np.isin(FAM, (1, 4))
FUNC = np.array([0, 3, 1, 3, 0, 1, 3, 2, 3, 0, 3, 2])[ROOT]  # 0 T, 1 PD, 2 D, 3 other
FUNC[(ROOT == 4) & ~MINOR] = 2
PAIR = np.where(MINOR, (ROOT + 3) % 12, ROOT)  # relative major and minor count as one: C = Am
CONS = np.array([1, -1, -1, 1, 1, 0, -1, 1, 1, 1, -1, -1])  # Yeh et al.: unison, thirds, fifth, sixths 1, fourth 0, rest -1
PCS = np.array([[np.mean([CONS[(m - r - p) % 12] for p in FAMILY_PCS[f]]) for m in range(12)] for r, f in zip(ROOT, FAM)])
_a = np.arange(12)[None] * np.pi * np.array([7 / 6, 3 / 2, 2 / 3])[:, None]
_w = np.array([1, 1, .5])[:, None]
TON = np.concatenate([_w * np.sin(_a), _w * np.cos(_a)])  # 6-D tonal space (Harte), 6 x 12
CTON = (CT / CT.sum(1, keepdims=True)) @ TON.T
GROUPS = {"fits the melody": ("sung_notes_in_chord", "consonance", "melody_chord_distance"),
          "varied enough": ("different_chords", "evenness", "songs_not_stuck"),
          "speed": ("changes_per_bar", "changes_slow_songs", "changes_fast_songs"),
          "moves naturally": ("jump_size", "moves_by_fourth_or_fifth", "changes_on_strong_beats"),
          "repeats": ("repeated_melody_same_chords", "pattern_returns"),
          "tonic, subdominant, dominant": ("function_share", "function_moves", "full_cadences")}


def stat(p, e, D, B, bpm):
    """Each measure as (sum, count) for one song; distributions are kept as counts."""
    y, m, pos = e["y"], e["eval"], e["pos"]
    p = np.where(y < 0, 0, p)
    q, t = p[m], y[m]
    pc = e["X"][:, 60:72][m].astype(float)
    sung, mel = pc.sum(), pc.sum(1) > 0
    prof = pc[mel] / pc[mel].sum(1, keepdims=True)
    ok = m[1:] & m[:-1]
    i = np.flatnonzero(ok & (p[1:] != p[:-1])) + 1
    a, b = p[i - 1], p[i]
    h = np.bincount(q, minlength=84) / len(q)
    step = (ROOT[b] - ROOT[a]) % 12
    same = [0, 0]
    for u, v in zip(*np.where(np.triu(D >= .9))):
        x, z = B[u] + np.arange(4), B[v] + np.arange(4)
        g = m[x] & m[z]
        same = [same[0] + (p[x] == p[z])[g].sum(), same[1] + g.sum()]
    S = np.array([s for s in B if s + 16 <= len(p) and (np.diff(pos[s:s + 16:4]) == 0).all() and pos[s] == 0 and m[s:s + 16].all()], int)
    back = n4 = 0
    if len(S):
        W = np.array([p[s:s + 16] for s in S])
        many = np.array([len(set(w)) > 1 for w in W])
        eq = ((W[:, None] == W[None]).sum(2) >= 14) & (abs(S[:, None] - S[None]) >= 16)
        back, n4 = (eq.any(1) & many).sum(), many.sum()
    f = FUNC[q]
    F = np.zeros((4, 4))
    fa, fb = FUNC[a], FUNC[b]
    np.add.at(F, (fa[fa != fb], fb[fa != fb]), 1)
    fs = FUNC[p[m]]
    run = fs[np.r_[True, fs[1:] != fs[:-1]]]
    cad = sum((run[k:k + 4] == (0, 1, 2, 0)).all() for k in range(len(run) - 3))
    r = dict(exact=((q == t).sum(), len(q)), same_if_relative=((PAIR[q] == PAIR[t]).sum(), len(q)), same_function=((f == FUNC[t]).sum(), len(q)),
             sung_notes_in_chord=((pc * CT[q]).sum(), sung), consonance=((pc * PCS[q]).sum(), sung),
             melody_chord_distance=(np.linalg.norm(prof @ TON.T - CTON[q[mel]], axis=1).sum(), mel.sum()),
             different_chords=(len(np.unique(q)), 1), evenness=(-(h[h > 0] * np.log(h[h > 0])).sum(), 1), songs_not_stuck=(h.max() <= .5, 1),
             changes_per_bar=(4 * len(i), ok.sum()), changes_slow_songs=(4 * len(i) * (bpm < 100), ok.sum() * (bpm < 100)), changes_fast_songs=(4 * len(i) * (bpm >= 120), ok.sum() * (bpm >= 120)),
             jump_size=(np.linalg.norm(CTON[a] - CTON[b], axis=1).sum(), len(i)), moves_by_fourth_or_fifth=(np.isin(step, (5, 7)).sum(), len(i)), changes_on_strong_beats=(np.isin(pos[i], (0, 2)).sum(), len(i)),
             repeated_melody_same_chords=same, pattern_returns=(back, n4), full_cadences=(100 * cad, len(q)))
    r = {k: np.array(v, float) for k, v in r.items()}
    return r | dict(func=np.bincount(f, minlength=4).astype(float), flow=F.ravel(), deg=np.bincount(q, minlength=84).astype(float))


def job(x):
    Q, e, bpm, other, C = x
    B = bars(e["pos"])
    D = similar(e["X"], B)
    s, n = C["structured"], C["more_changes_no_tempo"]
    P = {"real": e["y"], **{k: q.argmax(1) for k, q in Q.items()},
         "structured": structured(Q["R06 best"], e["X"], e["pos"], *s, D=D),
         "more changes": structured(Q["R06 best"], e["X"], e["pos"], *n[:5], cost(bpm, *n[5:]), D),
         "control: always I": np.zeros(len(e["y"]), int), "control: another song": np.resize(other, len(e["y"]))}
    return {k: stat(p, e, D, B, bpm) for k, p in P.items()}


def init(w):
    sg.W = w


def values(T):
    """Measures from stacked per-song sums; `T[k]` has songs (or redraws) already summed on axis 0."""
    v = {k: x[0] / max(x[1], 1e-9) for k, x in T.items() if len(x) == 2}
    return v, *(T[k] / max(T[k].sum(), 1e-9) for k in ("func", "flow"))


def scores(T, real):
    (v, f, g), (w, f0, g0) = values(T), values(real)
    s = {k: 100 * max(min(v[k], w[k]), 0) / max(v[k], w[k], 1e-9) for G in GROUPS.values() for k in G if k in v}
    s["function_share"], s["function_moves"] = 100 * np.minimum(f, f0).sum(), 100 * np.minimum(g, g0).sum()  # overlap of the two distributions
    o = {n: float(np.mean([s[k] for k in G])) for n, G in GROUPS.items()}
    return s, o, float(np.mean(list(o.values())))


if __name__ == "__main__":
    S, C, out = pickle.loads((AUTO / "songs.pkl").read_bytes()), json.loads(SCFG.read_text()), {}
    avg = lambda r, n, t: pickle.loads((AUTO / r / f"avg_{n}.pkl").read_bytes())[t]
    for t in ("val", "test"):
        Q0, E = load(t)
        bi = avg("R06", "BiLSTM", t)
        mix = lambda r, n: [(a + b) / 2 for a, b in zip(avg(r, n, t), bi)]
        M = {"R06 best": Q0, "R12 half-bar": mix("R12", "J_half_rep"), "R13 clean": mix("R13", "J_clean")}
        bpm = [float(S[e["id"]]["stats"]["bpm"]) for e in E]
        ys = [np.where(e["y"] < 0, 0, e["y"]) for e in E]
        with ProcessPoolExecutor(8, initializer=init, initargs=(moves(),)) as ex:
            R = list(ex.map(job, [({k: q[i] for k, q in M.items()}, e, bpm[i], ys[(i + 1) % len(E)], C) for i, e in enumerate(E)], chunksize=4))
        A = {n: {k: np.stack([r[n][k] for r in R]) for k in R[0][n]} for n in R[0]}
        I = np.random.default_rng(0).integers(len(R), size=(1000, len(R)))
        out[t] = {}
        for n, a in A.items():
            s, o, tot = scores({k: x.sum(0) for k, x in a.items()}, {k: x.sum(0) for k, x in A["real"].items()})
            v, f, _ = values({k: x.sum(0) for k, x in a.items()})
            b = [scores({k: x[i].sum(0) for k, x in a.items()}, {k: x[i].sum(0) for k, x in A["real"].items()})[2] for i in I]
            b0 = b if n == "R06 best" else b0 if n != "real" else None
            out[t][n] = dict(total=tot, groups=o, measures={k: float(x) for k, x in v.items()}, measure_scores=s, functions=dict(zip(("T", "PD", "D", "other"), f.tolist())),
                             roman={str(k): float(x) for k, x in enumerate(a["deg"].sum(0) / a["deg"].sum()) if x > .004}, total_minus_R06=None if b0 is None else np.quantile(np.array(b) - b0, (.025, .975)).tolist())
            print(f"\n{t} {n}: TOTAL {tot:.1f}", "minus R06", np.round(out[t][n]["total_minus_R06"], 1) if b0 is not None else "")
            print("  groups", {k: round(x) for k, x in o.items()})
            print("  values", {k: round(float(x), 3) for k, x in v.items()}, {k: round(x, 2) for k, x in out[t][n]["functions"].items()})
    (RUNS / "auto/musical.json").write_text(json.dumps(out, indent=1))
