"""Makes a clearly better recording from the person's own voice. Nothing is trained here; the person listens and picks.

words_on_tune: spoken words + a hum of the whole tune -> the words sung on the hummed tune and rhythm.
in_tune:       a sung or hummed recording -> the same take with every sure note on its semitone and even loudness; timing and length stay.
Known steps (speech-to-singing with a template, pitch correction, WORLD); the older bpdr_sts code is used unchanged.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from . import clear as C
from .join import SR, loud
_S = str(Path(__file__).resolve().parents[2] / "bpdr_sts" / "src")
if _S not in sys.path: sys.path.append(_S)
from bpdr_sts import hum_tune as H, song_maker as M, studio_voice as V
from bpdr_sts.decomposition import extract_disentangled_prosody, extract_f0_independent
LONGEST = 19.9; H.MAX_SONG_S = LONGEST
class CanNot(ValueError): """a message for the person"""
def _line(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, f, v, _ = extract_f0_independent(x.astype(np.float32), SR); return t, np.asarray(f, float), np.asarray(v, bool)
def _quiet(x: np.ndarray) -> np.ndarray:
    """WORLD is very slow on exact silence, so a sound nobody can hear is added"""
    return np.asarray(x, float) + np.random.default_rng(0).normal(0, 1e-5, len(x))
def heard(x: np.ndarray) -> List[Dict[str, float]]:
    from component1.handover import listen
    return [dict(on=float(a), off=float(a + d), cents=100 * float(m - 69)) for a, d, m in listen(x)["notes"]]
def finish(y: np.ndarray) -> np.ndarray:
    y = V._tone(V._even(np.asarray(y, float), SR), SR); y = M._room(y.astype(np.float32), SR, .05).astype(float); on = np.flatnonzero(np.abs(y) > .01 * np.abs(y).max()); y = y[max(0, on[0] - int(.15 * SR)): on[-1] + int(.25 * SR)]; y = y * (.12 / loud(y)); y = np.tanh(y * 1.1) / 1.1; return y * min(1., .93 / np.abs(y).max())

def give_time(syl: List[Dict[str, float]], notes: List[Dict[str, Any]], pace: float) -> Tuple[List[Dict[str, Any]], float]:
    """every syllable gets at least `pace` times the time it took when spoken; the notes after it move back. At most LONGEST in all"""
    on = np.array([k["onset_s"] for k in notes]); end = on[-1] + notes[-1]["duration_s"]; step = np.diff(np.r_[on, end]); v = np.array([s["v0"] for s in syl]); need = np.array([(min(v[i + 1] - v[i], s["off"] - s["v0"] + .12) if i + 1 < len(syl) and v[i + 1] > v[i] else s["off"] - s["v0"]) for i, s in enumerate(syl)]) * pace; new = np.maximum(step, np.clip(need, .12, .9)); most = LONGEST - .7
    if new.sum() > most: new = need_fit(step, new, most)
    at = on[0] + np.r_[0, np.cumsum(new)]; out = []
    for i, k in enumerate(notes): r = new[i] / step[i]; out.append(dict(k, onset_s=float(at[i]), duration_s=float(min(new[i], k["duration_s"] * r)), steps=[(float(at[i] + (b - on[i]) * r), q) for b, q in k["steps"]]))
    return out, float(at[-1] + .3)
def need_fit(step: np.ndarray, new: np.ndarray, most: float) -> np.ndarray:
    """too long: first the extra time is given back, then everything gets shorter"""
    if step.sum() < most: return step + (new - step) * (most - step.sum()) / (new.sum() - step.sum())
    return new * most / new.sum()

def plan(words: np.ndarray, hum: np.ndarray, short: float = .25, pace: float = 0., above: Any = None, finder: str = "old", talk: float = 0., notes: Any = None) -> Tuple[Any, List[Dict[str, Any]]]:
    """the words, taken apart once, and for each version which syllable is sung on which note. short: a quick note should last at least this long (s), by slowing the tune down (at most 1.6 times)"""
    x = _quiet(words); t, f, v = _line(x); p = extract_disentangled_prosody(x, SR, t, f, v)
    if finder == "net": from . import syllables as Y; p = dict(p, spans=Y.find(x))
    try: w = H.Words(x, SR, t, f, v, p["spans"], p["speaker_median_hz"]); tune = H.read_hum(heard(hum) if notes is None else notes); slow = float(np.clip(H.slow_down(w.syl, tune) * short / .25, 1., 1.6))
    except H.HumError as e: raise CanNot(str(e).replace("“", '"').replace("”", '"'))
    out: List[Dict[str, Any]] = []; mid = 69 + 12 * np.log2(w.median_hz / 440) + (5 if w.median_hz < 150 else 3)
    for kind in ("song", "close"):
        notes = tune["versions"][kind]
        if out and H.same_tune(notes, tune["versions"]["song"]): continue
        mean = np.mean([n["midi"] for n in notes]); up = 12 * int(round((mid - mean) / 12)) if above is None else int(round(69 + 12 * np.log2(w.median_hz / 440) + above - mean))      # above: how many semitones over the speaking voice the tune sits
        beat = 60 / tune["tempo_bpm"] * slow
        for _ in range(4):
            try: syl, sung, tunes, reps = H.lay_out(w.syl, notes, beat)
            except H.HumError as e: raise CanNot(str(e))
            first = min(k["beat"] for k in sung); total = .3 + max(k["beat"] + k["beats"] for k in sung) * beat - first * beat + .3
            if total <= LONGEST: break
            beat *= LONGEST / total * .99
        at = lambda b: round(.3 + (b - first) * beat, 4); out.append(dict(kind=kind, syl=syl, total=total, notes=[dict(onset_s=at(k["beat"]), duration_s=round(k["beats"] * beat, 4), midi=k["midi"] + up, steps=[(at(b), q + up) for b, q in k.get("steps", ())]) for k in sung]))
    if pace:
        for v in out: v["notes"], v["total"] = give_time(v["syl"], v["notes"], pace)
    if talk:
        for v in out: v["notes"], v["total"] = like_talking(v["syl"], v["notes"], talk)
    return w, out
def like_talking(syl: List[Dict[str, float]], notes: List[Dict[str, Any]], talk: float) -> Tuple[List[Dict[str, Any]], float]:
    """note starts moved part of the way (talk: 0 to 1) towards the rhythm the words were spoken in, slowed evenly to the length of the tune (1 to 1.6 times)"""
    on = np.array([k["onset_s"] for k in notes]); end = on[-1] + notes[-1]["duration_s"]; v = np.array([s["v0"] for s in syl])
    if len(v) != len(on) or np.any(np.diff(v) <= 0): return notes, end + .3
    last = syl[-1]["off"]; said_s = last - v[0]; slow = float(min(np.clip((end - on[0]) / said_s, 1., 1.6), (LONGEST - .9) / said_s)); said = on[0] + (v - v[0]) * slow; new = (1 - talk) * on + talk * said; z = (1 - talk) * end + talk * (on[0] + (last - v[0]) * slow); new = np.maximum.accumulate(new + np.arange(len(new)) * 1e-4); a, b = np.r_[on, end], np.r_[new, max(z, new[-1] + .15)]; out = []
    for i, k in enumerate(notes): r = (b[i + 1] - b[i]) / max(1e-3, a[i + 1] - a[i]); out.append(dict(k, onset_s=float(b[i]), duration_s=float(max(.06, k["duration_s"] * r)), steps=[(float(b[i] + (q - a[i]) * r), m) for q, m in k["steps"]]))
    return out, float(b[-1] + .3)
def render(w: Any, v: Dict[str, Any], how: str) -> np.ndarray:
    return finish(M.sing(w.x, SR, w.t, w.f0, w.voiced, v["syl"], v["notes"], v["total"], w.voice) if how == "old" else C.sing(w, v["syl"], v["notes"], v["total"], how))
def words_on_tune(words: np.ndarray, hum: np.ndarray) -> List[Dict[str, Any]]:
    """both on the tidied tune. "clear": the rhythm the words were spoken in, slowed evenly (a speech program finds about 89 to 94 of 100 words); "song": the rhythm of the hum (82 of 100)"""
    N = heard(hum); out = []
    for kind, more in (("clear", dict(finder="net", talk=1.)), ("song", {})): w, P = plan(words, hum, notes=N, **more); out.append(dict(kind=kind, sound=render(w, P[0], "old"), notes=P[0]["notes"]))
    return out

def only_voice(spans: List[Any], x: np.ndarray, t: np.ndarray, v: np.ndarray) -> List[Any]:
    """syllables that are really voice. A knock, a breath or room noise has almost no pitch, or is far softer than the rest; sung on a note it becomes loud noise"""
    said, db = [], []
    for s in spans: a, b = s.vowel_core_start_s, max(s.vowel_core_end_s, s.vowel_core_start_s + .02); k = (t >= a) & (t <= b); said.append(float(v[k].mean()) if k.any() else 0.); db.append(10 * np.log10(np.mean(x[int(a * SR): int(b * SR) + 1] ** 2) + 1e-10))
    return [s for s, q, d in zip(spans, said, db) if q >= .25 and d > np.percentile(db, 75) - 20]

def new_tunes(words: np.ndarray, by: str = "model", n: int = 3, seed: int = 0) -> List[Dict[str, Any]]:
    """n new tunes for words that were only read. by: "model" (ideas.py) or "rules" (song_maker). The rhythm is the spoken one, slowed 1.3 times"""
    from . import ideas as I, syllables as Y
    x = _quiet(words); t, f, v = _line(x); p = extract_disentangled_prosody(x, SR, t, f, v)
    spans = only_voice(Y.find(x), x, t, v)
    if len(spans) < 3: raise CanNot("We could not hear enough of your voice. Please record it again in a quiet place, closer to the microphone.")
    try: w = H.Words(x, SR, t, f, v, spans, p["speaker_median_hz"])
    except H.HumError as e: raise CanNot(str(e))
    S = w.syl; a = np.array([s["v0"] for s in S]); slow = min(1.3, (LONGEST - .9) / (S[-1]["off"] - a[0])); on = .3 + (a - a[0]) * slow; end = np.array([on[i + 1] if i + 1 < len(S) and S[i]["phrase"] == S[i + 1]["phrase"] else on[i] + (S[i]["off"] - a[i]) * slow + .12 for i in range(len(S))]); end = np.minimum(end, np.r_[on[1:], 99.]); dur = np.maximum(.06, end - on); out = []
    if by == "model": T = I.three(on, dur, [None] * len(S), seed=seed, n=n)
    else: T = [[q["semi"] for q in M.new_tune(M.phrase_sizes(S), "new_bright", 100 * seed + k)["notes"]][: len(S)] for k in range(n)]
    for tune in T:
        base = 69 + 12 * np.log2(w.median_hz / 440) + 3 - np.mean(tune); notes = [dict(onset_s=float(o), duration_s=float(d), midi=int(round(base)) + int(q), steps=[]) for o, d, q in zip(on, dur, tune)]; total = float(on[-1] + dur[-1] + .3); out.append(dict(kind=by, tune=[int(q) for q in tune], notes=notes, sound=finish(M.sing(w.x, SR, w.t, w.f0, w.voiced, S, notes, total, w.voice))))
    return out

def _even_notes(y: np.ndarray, on: np.ndarray) -> np.ndarray:
    """the gentle compressor of studio_voice, but the gaps (on = False) follow the notes beside them, so noise between notes is not lifted"""
    e = np.sqrt(V.smooth(y ** 2, int(.05 * SR)) + 1e-10); db = 20 * np.log10(e / np.percentile(e, 95) + 1e-6); g = np.where(db > -18, -(db + 18) * .45, 0.); i = np.flatnonzero(on & (db > -30))
    if len(i): g = np.interp(np.arange(len(y)), i, g[i])
    return y * 10 ** (V.smooth(g, int(.03 * SR)) / 20)
def in_tune(x: np.ndarray, T: np.ndarray, near_border: float = .05) -> np.ndarray:
    """What the person can choose to hear: every note we are sure of moved to its semitone, slides and wobble taken out, loudness evened, a little room.
    T: start, length, sung pitch of each note. Same length and same timing as x, so music made from accepted.wav fits under it. Never handed on"""
    from component1.repair import Voice
    x = np.asarray(x, float); W = Voice(_quiet(x), SR); own = np.isfinite(W.line); raw = np.interp(W.t, W.t[own], W.line[own]) if own.any() else np.zeros(len(W.t)); fast = V._steady(100 * raw, own) / 100; line, ts, m = W.line.copy(), np.arange(len(x)) / SR, np.zeros(len(x)); fade = .03
    sure = np.abs(T[:, 2] - np.round(T[:, 2])) <= .5 - near_border; want = np.full(len(W.t), np.nan); level = np.zeros(len(W.t)); loudness = np.array([loud(x[int(a * SR): max(int((a + d) * SR), int(a * SR) + 64)]) for a, d, _ in T])
    for i, (a, d, q) in enumerate(T):
        k = (W.t >= a) & (W.t < a + d); level[k] = np.clip((np.median(loudness) / loudness[i]) ** .5, .5, 2.) - 1
        if sure[i]: want[k] = np.round(q); m = np.maximum(m, np.clip(np.minimum((ts - a + fade) / fade, (a + d - ts + fade) / fade), 0, 1))
        else: want[k] = raw[k]
    has = np.isfinite(want)
    if not has.any() or not sure.any(): return x
    shift = V.smooth(np.where(has, want, np.interp(W.t, W.t[has], want[has])), .07 / .005); level = np.interp(W.t, W.t[has], level[has]); hold = np.interp(ts, W.t, V.smooth(level, .06 / .005)); line = np.where(own, shift + V.KEEP * fast, np.nan)
    y = (x * (1 - m) + W.make(line) * m) * (1 + hold); y = M._room(V._tone(_even_notes(y, np.interp(ts, W.t, has.astype(float)) > .5), SR).astype(np.float32), SR, .05).astype(float); y = np.tanh(y * (.12 / loud(y)) * 1.1) / 1.1; return y * min(1., .93 / np.abs(y).max())
