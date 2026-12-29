"""Training examples for One Tune: correct HumTrans tunes made messy in many ways, plus real hums of allowed singers.

Songs, not clips, are split. Not used here: singers M03-M05, the official VALID and TEST songs, and the team's Hooktheory test set.
The mess is written for this file and is not the simulator of tools/note_repair_eval.py, which is kept for testing.
"""
import collections, io, json, zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .note_repair import PROFILES
from .one_tune import DROP, EXACT, HALF, HUM, JOIN, KEEP, MAX_SLOTS, NL, NONE, features, hints, middle

HINTS = False      # set by the trainer: add the rule method's opinion to every example

ROOT = Path(__file__).resolve().parents[2]
HT = ROOT.parent / "datasets" / "humtrans"; H1 = ROOT.parent / "datasets" / "humtrans_r1"; MORE = ROOT.parent / "datasets"
SINGERS = ("F01", "F02", "F03", "F04", "F05", "M01")     # M02 is the test singer; M03-M05 are sealed


def tune_key(midi: np.ndarray, dur: np.ndarray) -> Tuple[int, int]:
    s = [(float((dur * np.log(PROFILES[m][(midi - k) % 12])).sum()), k, j) for j, m in enumerate(("major", "minor")) for k in range(12)]; return max(s)[1:]


def load_tunes() -> Dict[str, Dict[str, Any]]:
    """segment id -> on, off (quarter beats), midi, bpm, metre. Labels come only from allowed singers' files of official TRAIN songs."""
    import mido
    keys = json.loads((HT / "train_valid_test_keys.json").read_text())["TRAIN"]; first: Dict[str, str] = {}
    for k in sorted(keys):
        if k[:3] in SINGERS + ("M02",): first.setdefault("_".join(k.split("_")[1:3]), k)
    out = {}
    with zipfile.ZipFile(HT / "all_midi.zip") as z:
        for s, k in first.items():
            m = mido.MidiFile(file=io.BytesIO(z.read(f"midi_data/{k}.mid"))); t, on, o, bpm, sig = 0.0, {}, [], 120.0, (4, 4)
            for e in m:
                t += e.time
                if e.type == "set_tempo": bpm = 6e7 / e.tempo
                elif e.type == "time_signature": sig = (e.numerator, e.denominator)
                elif e.type == "note_on" and e.velocity > 0: on[e.note] = t
                elif e.type in ("note_on", "note_off") and e.note in on: o.append((on.pop(e.note), t, e.note))
            a = np.array(sorted(o)); q = 15.0 / bpm; out[s] = dict(on=np.round(a[:, 0] / q).astype(int), off=np.maximum(np.round(a[:, 1] / q), np.round(a[:, 0] / q) + 1).astype(int), midi=a[:, 2].astype(int), bpm=bpm, metre=sig)
    return out


def _cut(on: np.ndarray, off: np.ndarray, midi: np.ndarray, most: int = 44) -> List[Tuple[int, int]]:
    """Pieces of 12 to ``most`` notes that end at the longest rests or notes."""
    out, a, n = [], 0, len(on)
    while n - a >= 12:
        if n - a <= most: out.append((a, n)); break
        k = np.arange(a + 12, a + most + 1); w = on[k] - on[k - 1] + 2.0 * (on[k] - off[k - 1]) + .05 * (k - a); b = int(k[np.argmax(w)]); out.append((a, b)); a = b
    return out


def load_more() -> Dict[str, Dict[str, Any]]:
    """Tunes of POP909 (MIT) and Nottingham (GPL-3), cut into pieces and put on the quarter-beat grid. Same format as load_tunes, plus a given key for POP909."""
    import mido
    out: Dict[str, Dict[str, Any]] = {}; bad = collections.Counter(); names = {n: i for i, n in enumerate(("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"))}; names.update({"C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10, "Cb": 11, "Fb": 4, "E#": 5, "B#": 0})

    def notes(m: Any, track: Optional[str]) -> List[Tuple[float, float, int]]:
        """(start, end, pitch) in ticks"""
        o = []
        for tr in m.tracks:
            if track is not None and tr.name != track: continue
            t, on = 0, {}
            for e in tr:
                t += e.time
                if e.type == "note_on" and e.velocity > 0: on[e.note] = t
                elif e.type in ("note_on", "note_off") and e.note in on: o.append((on.pop(e.note), t, e.note))
        return sorted(o)

    def single(o: np.ndarray) -> np.ndarray:
        """one note at a time: the highest of notes that start together, each cut at the next start"""
        keep = [i for i in range(len(o)) if i + 1 == len(o) or o[i + 1, 0] > o[i, 0]]; o = o[keep]; o[:-1, 1] = np.minimum(o[:-1, 1], o[1:, 0]); return o

    for d in sorted((MORE / "pop909" / "POP909").iterdir()):
        try:
            m = mido.MidiFile(d / f"{d.name}.mid"); sec = []
            tempo = sorted((t, x) for tr in m.tracks for t, x in _tempi(tr)) or [(0, 500000)]; tk = np.array([t for t, _ in tempo], float); us = np.array([x for _, x in tempo], float) / 1e6 / m.ticks_per_beat; acc = np.concatenate([[0], np.cumsum(np.diff(tk) * us[:-1])]); clock = lambda x: (lambda i: acc[i] + (x - tk[i]) * us[i])(np.searchsorted(tk, x, "right") - 1)
            o = notes(m, "MELODY"); b = np.loadtxt(d / "beat_midi.txt"); down = np.flatnonzero(b[:, 2] > .5); step = np.diff(down)
            if len(o) < 24 or len(down) < 4 or np.mean(step == 4) < .8: bad["pop909 beats"] += 1; continue
            q = np.array([[clock(x[0]), clock(x[1]), x[2]] for x in o]); idx = np.arange(len(b)) - down[0]; g = lambda s: 4 * np.interp(s, b[:, 0], idx); s = g(q[:, 0]); off = np.abs(s - np.round(s))
            if np.mean(off < .3) < .8: bad["pop909 grid"] += 1; continue
            q = np.stack([np.round(s), np.maximum(np.round(g(q[:, 1])), np.round(s) + 1), q[:, 2]], 1).astype(int); q = q[(q[:, 0] >= 0)]; q = single(q); bpm = 60 / float(np.median(np.diff(b[:, 0]))); ks = [l.split() for l in (d / "key_audio.txt").read_text().splitlines() if l.strip()]; key = None
            if len(ks) == 1: r, mo = ks[0][2].split(":"); key = (names[r], int(mo.startswith("min")))
        except (OSError, ValueError, KeyError, EOFError, IndexError) as e: bad[f"pop909 {type(e).__name__}"] += 1; continue
        for i, (a, z) in enumerate(_cut(q[:, 0], q[:, 1], q[:, 2])):
            p = q[a:z]; base = 16 * (p[0, 0] // 16); out[f"pop{d.name}_{i}"] = dict(on=p[:, 0] - base, off=p[:, 1] - base, midi=p[:, 2], bpm=bpm, metre=(4, 4), **({"key": key} if key else {}))
    for f in sorted((MORE / "nottingham" / "MIDI" / "melody").glob("*.mid")):
        try:
            m = mido.MidiFile(f); o = notes(m, None); sig = next(((e.numerator, e.denominator) for tr in m.tracks for e in tr if e.type == "time_signature"), (0, 0)); us = next((e.tempo for tr in m.tracks for e in tr if e.type == "set_tempo"), 500000)
        except (OSError, ValueError, EOFError, IndexError) as e: bad[f"nottingham {type(e).__name__}"] += 1; continue
        if len(o) < 12: bad["nottingham short"] += 1; continue
        s = np.array(o, float); g = 4 / m.ticks_per_beat; x = s[:, 0] * g
        if np.mean(np.abs(x - np.round(x)) < .1) < .9: bad["nottingham grid"] += 1; continue
        q = single(np.stack([np.round(x), np.maximum(np.round(s[:, 1] * g), np.round(x) + 1), s[:, 2]], 1).astype(int))
        for i, (a, z) in enumerate(_cut(q[:, 0], q[:, 1], q[:, 2])):
            p = q[a:z]; base = 16 * (p[0, 0] // 16); out[f"not{f.stem}_{i}"] = dict(on=p[:, 0] - base, off=p[:, 1] - base, midi=p[:, 2], bpm=float(np.clip(6e7 / us, 70, 140)), metre=sig)
    out = {k: v for k, v in out.items() if np.ptp(v["midi"]) <= 30 and len(set(v["midi"])) > 2}; print("left out files:", dict(bad)); return out


def _tempi(tr: Any) -> List[Tuple[int, int]]:
    t, o = 0, []
    for e in tr:
        t += e.time
        if e.type == "set_tempo": o.append((t, e.tempo))
    return o


def runs(midi: np.ndarray, n: int = 8) -> set:
    """Every run of n melody steps with at least 4 different sizes: a fingerprint that does not depend on key or speed."""
    d = np.diff(midi); return {tuple(d[i:i + n]) for i in range(len(d) - n + 1) if len(set(d[i:i + n])) >= 4}


def without_copies(more: Dict[str, Any], kept_out: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Remove whole songs that share 12 steps in a row with any dev or test tune, and single pieces that share 8."""
    near, same = (set().union(*(runs(v["midi"], n) for v in kept_out.values())) for n in (8, 12)); drop = {k.rsplit("_", 1)[0] for k, v in more.items() if runs(v["midi"], 12) & same}
    return {k: v for k, v in more.items() if k.rsplit("_", 1)[0] not in drop and not runs(v["midi"], 8) & near}, sorted(drop)


def training_maker(tunes: Dict[str, Any], S: Dict[str, List[str]]) -> Tuple["Maker", Dict[str, Any]]:
    """HumTrans training songs + POP909 + Nottingham, all without copies of dev and test songs."""
    out = {k: v for k, v in tunes.items() if k.split("_")[0] in set(S["dev"]) | set(S["test"])}; mine = {k: v for k, v in tunes.items() if k.split("_")[0] in set(S["train"])}; big = load_more(); more, gone = without_copies(big, out); _, twin = without_copies(mine, out); songs = [s for s in S["train"] if s not in twin]
    m = Maker(tunes, songs, real_hums(tunes, songs), more); count = lambda L: dict(songs=len({k.rsplit("_", 1)[0] for k in L}), pieces=len(L), notes=int(sum(len(m.t[k]["on"]) for k in L)))
    return m, dict(humtrans=count(m.k), pop909=count(m.m["pop"]), nottingham=count(m.m["not"]), real_hums=len(m.h), copies_removed=dict(other_sets=gone, humtrans=twin, single_pieces=len(big) - len(more)))


def split_songs(tunes: Dict[str, Any]) -> Dict[str, List[str]]:
    """test = every song in the local M02 clips; dev = 45 others that local development singers hummed; train = the rest."""
    clips = [p.name[:-8] for p in (H1 / "analysis").glob("*.ref.npz")]; song = lambda k: k.split("_")[1]
    test = {song(k) for k in clips if k[:3] == "M02"}; can = sorted({song(k) for k in clips if k[:3] in SINGERS} - test); dev = set(np.random.default_rng(339).permutation(can)[:45].tolist()); every = {s.split("_")[0] for s in tunes}
    return dict(test=sorted(test), dev=sorted(dev), train=sorted(every - test - dev))


def same_frame(e: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A hum between two keys can be written a semitone up or down; both are right. Use the one that agrees with most of the rule method's notes,
    so that the answer is not a coin toss. Shifts notes and key together; needs the rule method's opinion in ``pit``."""
    if e["clue"] == NONE or e["pit"].shape[1] < 34: return e
    k = e["act"] == KEEP; d = np.round(e["pit"][k, 7] * 6).astype(int) - (e["note"][k] - HALF); v, c = np.unique(d, return_counts=True); near = np.abs(v) <= 2
    if not near.any(): return e
    s = int(max(zip(c[near], -np.abs(v[near]), v[near]))[2]); note = np.where(k, e["note"] + s, 0)
    return dict(e, note=note, key=int((e["key"] % 12 + s) % 12 + 12 * (e["key"] // 12))) if note[k].min() >= 0 and note[k].max() <= 2 * HALF else None


def example(on: np.ndarray, off: np.ndarray, cents: Optional[np.ndarray], clue: int, who: np.ndarray, T: Dict[str, Any], pause: Optional[np.ndarray] = None) -> Optional[Dict[str, np.ndarray]]:
    """who[i] = which tune note slot i sings (-1 = none). Builds inputs and answers; the tune is moved to the key of the hum."""
    n = len(on)
    if n < 3 or n > MAX_SLOTS or (who >= 0).sum() < 3: return None
    act = np.full(n, KEEP); last = -1
    for i, w in enumerate(who):
        if w < 0: act[i] = DROP
        elif w <= last: act[i] = JOIN
        else: last = w
    kept = np.flatnonzero(act == KEEP); midi = T["midi"]
    if cents is not None and clue != NONE:
        d = cents[kept] / 100.0 - midi[who[kept]]; up = int(np.round(np.median(d))); mid = middle(cents) / 100.0
    else:
        up, mid = 0, float(np.round(np.median(midi[who[kept]])))
    note = np.zeros(n, int); ln = np.zeros(n, int); note[kept] = midi[who[kept]] + up - int(mid) + HALF; st = T["on"][who[kept]]; ln[kept] = np.clip(np.diff(st, append=max(T["off"][who[kept[-1]]], st[-1] + 1)) - 1, 0, NL - 1)
    if note[kept].min() < 0 or note[kept].max() > 2 * HALF: return None
    k, mode = T["key"]; tim, pit = features(on, off, cents, clue, pause)
    if HINTS: pit = np.concatenate([pit, np.zeros((n, 27), np.float32) if cents is None or clue == NONE else hints(cents, on, off)], 1)
    return same_frame(dict(tim=tim, pit=pit, clue=clue, note=note, act=act, length=ln, first=int(st[0] % 16), bar_ok=T["metre"] in ((4, 4), (2, 4), (2, 2)), key=int((k + up - int(mid)) % 12 + 12 * mode)))


def messy_hum(T: Dict[str, Any], rng: np.random.Generator, bad: Optional[float] = None) -> Optional[Dict[str, np.ndarray]]:
    q = 15.0 / T["bpm"] * rng.uniform(.8, 1.35); on, off = T["on"] * q, T["off"] * q; n = len(on); S: List[List[float]] = []; ps, pm, bad = rng.uniform(0, .15), rng.uniform(0, .5), rng.uniform(0, 1) if bad is None else bad; i = 0
    while i < n:
        if rng.random() < .03 * bad: i += 1; continue
        a, b, w = on[i], off[i], i
        while i + 1 < n and ((T["midi"][i + 1] == T["midi"][i] and rng.random() < pm) or rng.random() < .03 * bad): i += 1; b = off[i]
        if b - a > .25 and rng.random() < ps: c = a + (b - a) * rng.uniform(.25, .75); S += [[a, c, w, 0], [c, b, w, 1]]
        else: S.append([a, b, w, 0])
        if rng.random() < .03 * bad: S.append([b, b + rng.uniform(.06, .15), -1, 0])
        i += 1
    x = np.array(S); who = x[:, 2].astype(int); m = len(x); j = rng.uniform(0, .07) * rng.standard_t(4, m); x[:, 0] += np.clip(j, -.15, .15); x[:, 0] = np.maximum.accumulate(x[:, 0] + np.arange(m) * 1e-3); x[:, 1] = x[:, 0] + np.maximum(.06, (x[:, 1] - x[:, 0]) * rng.uniform(.55, 1.0, m)); x[:-1, 1] = np.minimum(x[:-1, 1], np.maximum(x[1:, 0], x[:-1, 0] + .05))
    true = np.where(who >= 0, T["midi"][np.maximum(who, 0)], 0).astype(float); ref = true[who >= 0].mean(); true[who < 0] = ref + rng.normal(0, 4, (who < 0).sum()); sd = 140 * bad; walk = np.zeros(m); rho = rng.uniform(0, .8)
    for i in range(1, m): walk[i] = rho * walk[i - 1] + rng.normal(0, .5 * sd)
    c = 100 * true + (rng.uniform(1 - .4 * bad, 1 + .1 * bad) - 1) * 100 * (true - ref) + sd * .8 * rng.standard_t(5, m) / 1.29 + walk + rng.uniform(-180, 180) * bad * np.linspace(-.5, .5, m) + rng.uniform(-50, 50) + rng.normal(0, 8, m)
    return example(x[:, 0], x[:, 1], c, HUM, who, T)


def speech_only(T: Dict[str, Any], rng: np.random.Generator) -> Optional[Dict[str, np.ndarray]]:
    """Spoken syllables have their own lengths; only pauses hint at the tune's phrases."""
    n = len(T["on"]); rest = np.append(T["on"][1:] - T["off"][:-1], 4) + np.append(np.diff(T["on"]) - 4, 4).clip(0); end = (rest >= 4) & (rng.random(n) < .85) | (rng.random(n) < .03); end[-1] = True
    d = np.exp(rng.normal(np.log(.17), .45, n)).clip(.05, .5) * (1 + .35 * end); g = np.where(end, rng.uniform(.3, .8, n), rng.exponential(.04, n)); on = np.concatenate([[0], np.cumsum(d + g)[:-1]]); return example(on, on + d, None, NONE, np.arange(n), T, end)


def ready(T: Dict[str, Any], rng: np.random.Generator) -> Optional[Dict[str, np.ndarray]]:
    q = 15.0 / T["bpm"] * rng.uniform(.8, 1.35); return example(T["on"] * q, T["off"] * q, 100.0 * T["midi"], EXACT, np.arange(len(T["on"])), T)


def real_hums(tunes: Dict[str, Any], songs: List[str], singers: Tuple[str, ...] = SINGERS) -> List[Tuple[str, Dict[str, Any]]]:
    """Notes found in real hums (cached pitch tracks), matched to the tune's notes by time."""
    from .hum_tune import hum_notes
    out = []
    for p in sorted((H1 / "analysis").glob("*.ref.npz")):
        k = p.name[:-8]; s = "_".join(k.split("_")[1:3]); f = ROOT / "results/note_repair/f0_cache" / f"{k}.npz"
        if k[:3] not in singers or k.split("_")[1] not in songs or s not in tunes or not f.is_file(): continue
        z, r = np.load(f), np.load(p); nid = r["nid"]; ids = np.unique(nid[nid >= 0])
        if len(ids) < 4 or ids.max() >= len(tunes[s]["on"]): continue
        w = [np.flatnonzero(nid == i) for i in ids]; lo, hi = np.array([q[0] * .02 for q in w]), np.array([q[-1] * .02 + .02 for q in w]); h = hum_notes(z["t"], z["f"], z["v"].astype(bool), z["e"])
        if len(h) < 4: continue
        who = []
        for a in h:
            ov = np.minimum(hi, a["off"]) - np.maximum(lo, a["on"]); j = int(ov.argmax()); who.append(int(ids[j]) if ov[j] > .02 else -1)
        out.append((k, dict(on=np.array([a["on"] for a in h]), off=np.array([a["off"] for a in h]), cents=np.array([a["cents"] for a in h]), who=np.array(who), seg=s)))
    return out


def worse(h: Dict[str, Any], T: Dict[str, Any], rng: np.random.Generator) -> Optional[Dict[str, np.ndarray]]:
    """A real hum, sometimes with extra pitch mistakes, so that note finding errors stay real."""
    n = len(h["on"]); bad = rng.uniform(0, 1) if rng.random() < .7 else 0.0; c = h["cents"]; c = c + 110 * bad * rng.standard_t(5, n) / 1.29 + (rng.uniform(1 - .4 * bad, 1) - 1) * (c - np.median(c)) + rng.uniform(-150, 150) * bad * np.linspace(-.5, .5, n) + rng.uniform(-50, 50)
    return example(h["on"], h["off"], c, HUM, h["who"], T)


class Maker:
    def __init__(self, tunes: Dict[str, Any], songs: List[str], hums: List[Tuple[str, Dict[str, Any]]], more: Optional[Dict[str, Any]] = None) -> None:
        self.t = {k: v for k, v in tunes.items() if k.split("_")[0] in set(songs)}; self.k = sorted(self.t); self.h = hums; self.m = {p: [k for k in sorted(more or {}) if k.startswith(p)] for p in ("pop", "not")}; self.t.update(more or {})
        for v in self.t.values():
            if "key" not in v: v["key"] = tune_key(v["midi"], (v["off"] - v["on"]).astype(float))

    def one(self, rng: np.random.Generator, mode: Optional[str] = None) -> Dict[str, np.ndarray]:
        while True:
            m = mode or rng.choice(["messy", "real", "speech", "ready"], p=[.5, .22, .2, .08])
            if m == "real" and self.h: h = self.h[rng.integers(len(self.h))][1]; e = worse(h, self.t[h["seg"]], rng)
            else:
                g = self.k if not self.m["pop"] else [self.k, self.m["pop"], self.m["not"]][rng.choice(3, p=[.4, .42, .18])]; T = self.t[g[rng.integers(len(g))]]; n = len(T["on"])
                if m != "real" and n > 12 and rng.random() < .5:                                      # part of a tune, starting at any note
                    a = int(rng.integers(0, n - 8)); b = int(rng.integers(a + 8, n + 1)); base = 16 * (T["on"][a] // 16); T = dict(T, on=T["on"][a:b] - base, off=T["off"][a:b] - base, midi=T["midi"][a:b])
                e = speech_only(T, rng) if m == "speech" else ready(T, rng) if m == "ready" else messy_hum(T, rng)
            if e is not None: return e


def collate(L: List[Dict[str, np.ndarray]]) -> Dict[str, Any]:
    import torch
    n = max(len(e["note"]) for e in L); f = lambda k, fill: torch.from_numpy(np.stack([np.concatenate([e[k], np.full((n - len(e[k]), *e[k].shape[1:]), fill, e[k].dtype)]) for e in L])); g = lambda k: torch.tensor([int(e[k]) for e in L])
    pad = torch.arange(n)[None] >= torch.tensor([len(e["note"]) for e in L])[:, None]
    return dict(tim=f("tim", 0), pit=f("pit", 0), note=f("note", 0).long(), act=f("act", 0).long(), length=f("length", 0).long(), clue=g("clue"), first=g("first"), bar_ok=g("bar_ok"), key=g("key"), pad=pad)
