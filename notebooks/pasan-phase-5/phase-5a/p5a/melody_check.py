"""Which genres have poor sung melodies? Read-only check of every extracted song.  python -m p5a.melody_check; then `report` for the genre table
Asked for by Pasan after the second listening test (1 Jan 2027). Writes runs/auto/melody_check.json and melody_check_songs.csv.

Signs of a poor melody, per song, sung notes only:
  disagree   share of singing time where the two pitch extractors (GAME and PESTO) differ by over a semitone, octaves ignored
  jumps      share of moves between close notes that are larger than a fifth
  zigzag     share of notes reached by a jump of 5+ semitones and left by one in the other direction
  short      share of notes under 0.1 s
  out_scale  share of singing time outside the best major scale, per 64 beats
  offgrid    average distance from the nearest semitone in cents, after removing the song's own tuning
Reference: human Hooktheory melodies of the same songs, placed by their chords (`right` = share of time with the same note name)."""
import collections
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .audit import matched_pairs
from .config import RUNS, TRACKS
from .sources import load_hooktheory, read_track

SIGNS = ("disagree", "jumps", "zigzag", "short", "out_scale", "offgrid")
SCALES = np.array([np.roll(np.isin(np.arange(12), (0, 2, 4, 5, 7, 9, 11)), k) for k in range(12)], float)


def one(i):
    s = read_track(TRACKS / i)
    if not s:
        return None
    N = json.loads((TRACKS / i / "vocal_melody.json").read_text())["notes"]
    v = s["notes"][s["src"] == 0]
    r = dict(id=i, title=s["title"], artist=s["artist"], genre=s["primary_genre"], notes=len(N), voiced=s["stats"].get("vocal_voiced_ratio"), bpm=s["stats"]["bpm"],
             rap="likely_rap_or_speech" in s["tags"], rough="rough_or_fragmented_vocals" in s["tags"], low="low_vocal_or_instrumental" in s["tags"])
    if len(N) >= 30:
        a = np.array([[n["onset_sec"], n["offset_sec"], n["midi_pitch"], n["raw_game_midi"], n.get("f0_median_midi") or np.nan] for n in N], float)
        d = a[:, 1] - a[:, 0]
        k = np.isfinite(a[:, 4]) & (a[:, 4] > 0)
        diff = np.abs((a[:, 3] - a[:, 4] + 6) % 12 - 6)
        z = np.exp(2j * np.pi * a[:, 2])
        off = np.angle((z * d).sum()) / 2 / np.pi
        res = np.abs((a[:, 2] - off + .5) % 1 - .5)
        step = np.diff(np.round(a[:, 2] - off))
        near = (a[1:, 0] - a[:-1, 1]) < .5
        pcp = collections.defaultdict(lambda: np.zeros(12))
        for o, e, m in v:
            pcp[int(o) // 64][int(m) % 12] += e - o
        T = sum(p.sum() for p in pcp.values())
        c, hit, tot = s["chord_abs"], 0, 0
        from .harmony import CHORD_TONES
        for o, e, m in v:
            b = int(min(max((o + e) / 2, 0), len(c) - 1))
            if c[b] >= 0:
                tot += e - o
                hit += (e - o) * bool(CHORD_TONES[c[b], int(m) % 12])
        r |= dict(disagree=(d * (diff > 1))[k].sum() / max(d[k].sum(), 1e-9), jumps=(np.abs(step) > 7)[near].mean() if near.any() else 0,
                  zigzag=((step[:-1] * step[1:] < 0) & (np.abs(step[:-1]) >= 5) & (np.abs(step[1:]) >= 5) & near[:-1] & near[1:]).mean(), short=(d < .1).mean(),
                  out_scale=1 - sum((SCALES @ p).max() for p in pcp.values()) / max(T, 1e-9), offgrid=100 * (res * d).sum() / d.sum(), on_chord=hit / max(tot, 1e-9))
        r = {k: float(x) if isinstance(x, (np.floating, np.bool_)) else x for k, x in r.items()}
    return r, (dict(id=i, artist=s["artist"], title=s["title"], chord_abs=s["chord_abs"], v=v))


def place(c, h):
    """Best place of a human section by chord roots: score, first beat, tempo ratio (song beats per human beat)."""
    best = (0, 0, 1)
    for r in (1, 2, .5):
        hc = h["chord_abs"]
        hc = np.repeat(hc, 2) if r == 2 else hc[::2] if r == .5 else hc
        if len(hc) > len(c) or len(hc) < 8:
            continue
        W = np.lib.stride_tricks.sliding_window_view(c, len(hc))
        z = ((W // 7 == hc // 7) & (W >= 0) & (hc >= 0)).sum(1) / max((hc >= 0).sum(), 1)
        if z.max() > best[0]:
            best = (float(z.max()), int(z.argmax()), r)
    return best


def grid(notes, n):
    """Note name per quarter beat, -1 for silence."""
    g = np.full(n * 4, -1)
    for o, e, m in notes:
        g[max(int(round(o * 4)), 0):max(int(round(e * 4)), 0)] = int(m) % 12
    return g


def compare(s, h):
    q, i, r = place(s["chord_abs"], h)
    if q < .7:
        return None
    n = int(len(h["chord_abs"]) * r)
    H = grid([(o * r, e * r, m) for o, e, m in h["notes"]], n)
    V = grid([(o - i, e - i, m) for o, e, m in s["v"] if e > i and o < i + n], n)
    both = (H >= 0) & (V >= 0)
    near = np.zeros(len(H), bool)
    for k in (-1, 0, 1):  # a quarter beat early or late is fine
        near |= np.roll(H, k) == V
    return (near & both).sum(), both.sum(), (H >= 0).sum()


def ranks(a):
    """Share of songs with a lower value, ties averaged."""
    a = np.asarray(a, float)
    o = np.sort(a)
    return (np.searchsorted(o, a) + np.searchsorted(o, a, "right")) / 2 / len(a)


def corr(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def report():
    """Genre table. `poor` = the worst fifth of all songs by the average rank of the six signs."""
    from .suggest import load
    F = [{k: (v if k in ("id", "title", "artist", "genre") else v == "True" if v in ("True", "False") else float(v) if v else np.nan) for k, v in r.items()}
         for r in csv.DictReader((RUNS / "auto/melody_check_songs.csv").open())]
    A = [r for r in F if r["disagree"] == r["disagree"]]
    score = np.mean([ranks([r[k] for r in A]) for k in SIGNS], 0)
    for r, x in zip(A, ranks(score)):
        r["bad"] = float(x)
    H = [r for r in A if r["right"] == r["right"]]
    rng = np.random.default_rng(0)
    b = [corr([H[i]["bad"] for i in I], [H[i]["right"] for i in I]) for I in rng.integers(len(H), size=(1000, len(H)))]
    out = dict(songs=len(F), scored=len(A), human=dict(songs=len(H), rank_correlation=round(corr([r["bad"] for r in H], [r["right"] for r in H]), 3), interval=[round(float(x), 2) for x in np.quantile(b, (.025, .975))],
                                                       right_by_third=[round(float(np.mean([r["right"] for r in H if lo <= r["bad"] < hi])), 3) for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))]))
    by, P = {r["id"]: r for r in A}, []
    for t in ("val", "test"):
        Q, E = load(t)
        for q, e in zip(Q, E):
            m = e["eval"]
            if m.any() and e["id"] in by:
                P.append(dict(by[e["id"]], hit=(q.argmax(1) == e["y"])[m].sum(), one=(e["y"] == 0)[m].sum(), n=m.sum(), top=np.bincount(e["y"][m]).max()))
    acc = lambda R, k="hit": round(100 * float(sum(r[k] for r in R) / sum(r["n"] for r in R)), 1) if R else None
    out["model"] = dict(songs=len(P), rank_correlation=round(corr([r["bad"] for r in P], [r["hit"] / r["n"] for r in P]), 3),
                        exact_by_fifth=[acc([r for r in P if i / 5 <= r["bad"] < (i + 1) / 5 + (i == 4)]) for i in range(5)], songs_by_fifth=[sum(i / 5 <= r["bad"] < (i + 1) / 5 + (i == 4) for r in P) for i in range(5)])
    g = {}
    for n in sorted({r["genre"] for r in F}):
        R, Z, h, p = ([r for r in X if r["genre"] == n] for X in (F, A, H, P))
        g[n] = dict(songs=len(R), poor=round(100 * np.mean([r["bad"] >= .8 for r in Z])), very_good=round(100 * np.mean([r["bad"] < .2 for r in Z])), median_rank=round(100 * float(np.median([r["bad"] for r in Z]))),
                    rap=round(100 * np.mean([r["rap"] for r in R])), unusable=round(100 * np.mean([r["rap"] or r["rough"] or r["low"] for r in R])), disagree=round(100 * float(np.median([r["disagree"] for r in Z])), 1),
                    out_scale=round(100 * float(np.median([r["out_scale"] for r in Z])), 1), jumps=round(100 * float(np.median([r["jumps"] for r in Z])), 1), human=len(h), right=round(100 * np.mean([r["right"] for r in h])) if h else None,
                    model_songs=len(p), exact=acc(p), always_I=acc(p, "one"))
    out["genres"] = dict(sorted(g.items(), key=lambda x: -x[1]["poor"]))
    for k, v in out.items():
        print(k, v) if k != "genres" else [print(f"{n:22s}", x) for n, x in v.items()]
    (RUNS / "auto/melody_check.json").write_text(json.dumps(out, indent=1, default=float))
    return A


if __name__ == "__main__":
    if "report" in sys.argv:
        report()
        sys.exit()
    ids = sorted(p.name for p in TRACKS.iterdir() if p.is_dir() and not p.name.startswith("."))
    with ProcessPoolExecutor(10) as ex:
        R = [x for x in ex.map(one, ids, chunksize=32) if x]
    F, M = [r for r, _ in R], [m for _, m in R]
    by = {r["id"]: r for r in F}
    T = collections.defaultdict(list)
    for s, h in matched_pairs(M, load_hooktheory()):
        c = compare(s, h)
        if c and c[1] >= 16:
            T[s["id"]].append(c)
    for i, c in T.items():
        a, b, n = np.array(c).sum(0)
        by[i]["right"], by[i]["found"] = float(a / b), float(b / n)
    keys = sorted({k for r in F for k in r}, key=lambda k: list(F[0]).index(k) if k in F[0] else 99)
    with (RUNS / "auto/melody_check_songs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(F)
    print(len(F), "songs read,", sum("disagree" in r for r in F), "with 30+ sung notes,", len(T), "with a human melody")
