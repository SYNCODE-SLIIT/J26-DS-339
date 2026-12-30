"""Component 1: one recording in, one `accepted.wav` out, or a request to record again. Nothing else is handed over.

First it writes down the notes. When the recording is humming, a small Transformer decides which semitone was meant (engine/note_chooser.py).
What it changes, so that the next part's FIXED note reader hears the notes that were sung:
1. the loudness, for less than a tenth of a second at some note changes (the method of 1.2.0, unchanged);
2. where the reader still hears a note differently from us: that note is held steady at its nearest semitone, or for humming at the semitone that was probably meant (repair.py). All other notes keep the person's own pitch.
Length stays the same. Every edit is checked with the reader, and taken back when it does not help. The changed sound is made for the next part, not for listening:
people hear `listen.wav` instead: the same steadied notes without any cut, and with background noise taken out (clean.py). Only `accepted.wav` is handed on.
"""
from __future__ import annotations
import hashlib, importlib, json, os, sys, tempfile, threading
from math import gcd
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import numpy as np
import soundfile as sf

VERSION = "component1-2.4.0"
SR = 22050                              # the rate the shared pipeline expects
SHORTEST, LONGEST = 2.0, 20.0           # seconds
SILENT = .003                           # highest sample below this = nothing was recorded
TALKING = .95                           # send back only when talking is nearly certain
BEFORE, AFTER = .09, .07                # seconds that may be softened before / after a note change
DB_B, DB_A = 18., 12.                   # most softening before / after, in dB
ROUNDS, NEAR = 2, .25                   # rounds of asking the reader; how far away a note still counts as the same one
NOISE_EAR = False                       # a second pitch tool for noisy rooms: tested 28 December, did not pass, stays off. Kept only so that the test can be repeated
LEAD = .3                               # seconds of near silence put in front before we listen: a note that starts at the edge of the file is lost without it. Only when a version is asked for by name
CENTRE = True                           # with the meant notes, a note close to the border of two semitones may be steadied too
PAUSES = True                           # silent pauses in the handed-on file (2.4); False = exactly 2.3
Reader = Callable[[np.ndarray], np.ndarray]
_LOCK = threading.Lock(); _FINDERS: List[Tuple[Any, float]] = []


# ---- the next part ---------------------------------------------------------------------------------------------------------------------------------------------
def _next_part() -> Any:
    """The melody part's `analyze_vocal`: installed, or in the folder named by COMPONENT1_NEXT_PART, or in a `src` folder above this one"""
    places = [Path(p) for p in [os.environ.get("COMPONENT1_NEXT_PART")] if p] + [q / "src" for q in Path(__file__).resolve().parents]
    try: return importlib.import_module("melody_understanding.pipeline").analyze_vocal
    except ImportError:
        for p in places:
            if (p / "melody_understanding/pipeline.py").is_file(): sys.path.append(str(p)); importlib.invalidate_caches(); return importlib.import_module("melody_understanding.pipeline").analyze_vocal
    raise ImportError("the melody part (melody_understanding) was not found; set COMPONENT1_NEXT_PART to its src folder")

def next_reader(x: np.ndarray) -> np.ndarray:
    """What the unchanged melody part reads: rows of start, length, semitone"""
    analyze = _next_part()
    with tempfile.TemporaryDirectory() as d: p = Path(d) / "accepted.wav"; sf.write(p, x, SR, subtype="PCM_16"); notes = analyze(p, trim=False)[0]["notes"]
    return np.array([[n["onset_s"], n["duration_s"], n["pitch_midi"]] for n in notes], float).reshape(-1, 3)


# ---- the method ------------------------------------------------------------------------------------------------------------------------------------------------
def gain(k: np.ndarray, on: np.ndarray, n: int) -> np.ndarray:
    """One knob for each note change, -1..1. Below 0: softer just before it; above 0: softer just after it. Returns one factor for each sample"""
    t = np.arange(int(n / SR / .002) + 2) * .002; g = np.zeros(len(t))
    for v, s in zip(k, on):
        if v:
            a, b, d = (s - BEFORE, s, DB_B) if v < 0 else (s, s + AFTER, DB_A)
            g = np.minimum(g, -d * abs(v) * np.clip(np.minimum((t - a + .01) / .02, (b - t + .01) / .02), 0, 1))
    return 10 ** (np.interp(np.arange(n) / SR, t, g) / 20)

def errors(notes: np.ndarray, T: np.ndarray) -> np.ndarray:
    """How late (+) or early (-) the reader starts each inside note, in seconds; 1 when it is not there"""
    e = np.ones(len(T))
    for i, (s, _, q) in enumerate(T):
        j = np.flatnonzero((np.abs(notes[:, 0] - s) < NEAR) & (np.abs(notes[:, 2] - q) <= .8)) if len(notes) else []
        if len(j): d = notes[j, 0] - s; e[i] = d[np.argmin(np.abs(d))]
    return e

def shape(x: np.ndarray, T: np.ndarray, reader: Reader) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """T: inside notes (start, length, sung pitch). Returns the sound, the knobs, and what the reader read before and after"""
    on, n = T[:, 0], len(x); first = reader(x); e = e0 = errors(first, T); k = np.zeros(len(T)); best, kept = np.abs(e0), k.copy()
    right = lambda r: float(np.mean(np.abs(errors(r, T)) <= .05))
    for _ in range(ROUNDS):
        k = np.where(np.abs(e) < 1, np.clip(k - .7 * np.where(np.abs(e) > .015, e, 0) / .06, -1, 1), kept)
        e = errors(reader(x * gain(k, on, n)), T); better = np.abs(e) < best; best, kept = np.where(better, np.abs(e), best), np.where(better, k, kept)
    kept[np.abs(e0) - best < .01] = 0                                                   # it must bring the start at least 10 ms closer
    y = x * gain(kept, on, n); now = reader(y); worse = np.abs(errors(now, T)) > np.abs(e0) + .005
    if worse.any(): kept[worse] = 0; y = x * gain(kept, on, n); now = reader(y)
    return (y, kept, first, now) if right(now) > right(first) else (x, kept * 0, first, first)


# ---- inside use only: where notes change, and is it talking ----------------------------------------------------------------------------------------------------
def _finders() -> List[Tuple[Any, float]]:
    if not _FINDERS:
        import torch
        from .engine.hum_reader import HumReader
        with np.load(Path(__file__).parent / "engine/note_finders.npz") as z:
            for i in "123": m = HumReader(); m.load_state_dict({k[2:]: torch.from_numpy(z[k]) for k in z.files if k[0] == i and k != f"{i}/cut"}); _FINDERS.append((m.eval(), float(z[f"{i}/cut"])))
    return _FINDERS

def listen(x: np.ndarray, notes: str = "") -> Dict[str, Any]:
    """notes: "" as tested (the meant notes for humming, the sung ones for everything else), "sung" or "meant" when the person asked for the other version.
    notes (start, length, pitch; for humming the pitch that was probably meant), the sung pitches, the kind of voice, and the pitch line for the chart"""
    import torch
    from .engine import hum_reader as H, voice_kind
    from .engine.decomposition import extract_f0_independent
    from .engine.note_repair import frame_energy_db
    from .engine.preprocess import preprocess_universal_vocal
    lead = LEAD if notes else 0.
    if lead: x = np.r_[np.random.default_rng(0).normal(0, .001, int(lead * SR)), x]
    z, _ = preprocess_universal_vocal(x.astype(np.float32), SR, enable_hdemucs=False); t, f, v, tool = extract_f0_independent(z, SR); noisy, trouble = 0., ""
    if NOISE_EAR:
        try:
            from .engine import noise_ear as E
            S = E.swift(x, SR); noisy = E.disagree(t, f, v, S)
            if noisy >= E.NOISY: z, t, f, v = E.listen_again(x, SR, S, lambda y, sr: preprocess_universal_vocal(y, sr, enable_hdemucs=False)[0], extract_f0_independent)
        except Exception as e: noisy, trouble = 0., f"The noisy-room check did not work ({type(e).__name__})."
    db = frame_energy_db(z, SR, t); chance = voice_kind.tell(z, SR, t, f, v)["chance"]
    if tool != "parselmouth": raise RuntimeError("praat-parselmouth is not installed")     # the finders were trained on its pitch line
    with torch.no_grad(): X = torch.from_numpy(H.features(z, SR, t, f, v))[None]; F = _finders(); P = np.mean([torch.sigmoid(m(X))[0].numpy() for m, _ in F], 0)
    N = H.with_pitch(H.to_notes(P[:, 0], P[:, 1], float(np.mean([c for _, c in F]))), t, f, v, db); step = max(1, len(t) // 480); hz = np.where(np.asarray(v, bool), np.nan_to_num(f), 0.)
    T = np.array([[n["on"], n["off"] - n["on"], n["cents"] / 100 + 69] for n in N], float).reshape(-1, 3); sung = T[:, 2].copy(); kind = max(chance, key=chance.get) if chance else ""; warning = trouble
    other = 0; certain = None; use = notes or ("meant" if kind == "humming" else "sung")
    if len(T) >= 3:
        try:
            from .engine.note_chooser import choose
            M, _, certain = choose(T, np.asarray(t), np.asarray(f), np.asarray(v), np.asarray(db)); other = int((np.round(M[:, 2]) != np.round(sung)).sum()); T = M if use == "meant" else T
        except Exception as e:
            if use == "meant": warning = f"The meant notes could not be chosen, so the sung ones were used ({type(e).__name__})."
    if lead:                                                                              # back to the times of the recording
        end = T[:, 0] + T[:, 1] - lead; T = T.copy(); T[:, 0] = np.maximum(0, T[:, 0] - lead); T[:, 1] = end - T[:, 0]; k = T[:, 1] > .03; T, sung = T[k], sung[k]; k = np.asarray(t) >= lead; t, hz = np.asarray(t)[k] - lead, hz[k]
    return dict(notes=T, sung=sung, kind=kind, used=use, other=other, certain=certain, warning=warning, noisy=round(noisy, 3), talking=float(chance.get("speech", 0.)), voiced=float(np.mean(hz > 0)), times=t[::step].round(3).tolist(), f0=[round(float(h), 1) if h > 0 else None for h in hz[::step]])


# ---- the component ---------------------------------------------------------------------------------------------------------------------------------------------
def _load(source: Path) -> Tuple[np.ndarray, int]:
    raw, sr = sf.read(source, dtype="float64", always_2d=True)
    if not raw.size or not np.isfinite(raw).all(): raise ValueError("empty or damaged")
    return raw[:, int(np.argmax((raw ** 2).mean(0)))], int(sr)                          # the louder channel: mixing two may cancel the voice

def _to_rate(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR: return x
    from scipy.signal import resample_poly
    g = gcd(sr, SR); y = resample_poly(x, SR // g, sr // g); n = round(len(x) * SR / sr); return np.pad(y, (0, max(0, n - len(y))))[:n]

def as_is(source: Any, folder: Any) -> str:
    """folder/accepted.wav with nothing changed but the format. For a caller that cannot ask the person to record again"""
    x, sr = _load(Path(source)); x = _to_rate(x, sr); target = Path(folder) / "accepted.wav"; target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, x * min(1., .98 / max(float(np.abs(x).max()), 1e-9)), SR, subtype="PCM_16"); return str(target)

def once(reader: Reader) -> Reader:
    """the same sound is read only once: same answers, less waiting"""
    known: Dict[bytes, np.ndarray] = {}
    def read(x: np.ndarray) -> np.ndarray:
        k = hashlib.sha256(np.ascontiguousarray(x).tobytes()).digest()
        if k not in known: known[k] = reader(x)
        return known[k].copy()
    return read

def enough(x: np.ndarray, T: np.ndarray, reader: Reader) -> bool:
    """Our own finder heard fewer than three notes. Somebody may still have sung well: at least a second of voice, and the next part reads three notes or more once the pauses are silent"""
    if not PAUSES: return False
    try:
        from .pauses import quiet, sings
        t, v = sings(x, SR); return bool(v.sum() * np.median(np.diff(t)) >= 1. and len(reader(quiet(x, SR, T))) >= 3)
    except Exception: return False

def prepare(source: Any, folder: Any, reader: Reader = next_reader, notes: str = "", sure: bool = False) -> Dict[str, Any]:
    """notes: see `listen`. sure: the person says it is a tune, so it is not sent back for sounding like talking.
    Writes folder/accepted.wav and folder/component1_report.json and returns the report.
    handoff_status: ACCEPT_PREPARED, ACCEPT_UNCHANGED, RERECORD_REQUIRED or TECHNICAL_FAILURE. `accepted_audio` is None for the last two."""
    reader = once(reader); source, folder = Path(source), Path(folder); folder.mkdir(parents=True, exist_ok=True); target = folder / "accepted.wav"
    for old in ("listen.wav", "clean.wav"):
        if (folder / old).resolve() != source.resolve(): (folder / old).unlink(missing_ok=True)
    if target.exists() and target.resolve() != source.resolve(): target.unlink()          # an old result must never be taken for this one
    out: Dict[str, Any] = dict(version=VERSION, accepted_audio=None, warnings=[], changes=[], chart={})
    def done(status: str, message: str, reason: str = "") -> Dict[str, Any]:
        out.update(handoff_status=status, message=message, reason=reason or ("" if status.startswith("ACCEPT") else message)); part = folder / "component1_report.part"; part.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8"); part.replace(folder / "component1_report.json"); return out
    try: x, sr = _load(source); seconds = len(x) / sr; x = x if seconds > LONGEST + .05 else _to_rate(x, sr); out["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    except Exception as e: return done("TECHNICAL_FAILURE", "We could not read this sound file.", f"We could not read this sound file ({type(e).__name__}).")
    top = float(np.abs(x).max()); out["seconds"] = seconds
    if seconds > LONGEST + .05: return done("RERECORD_REQUIRED", "Please keep it under 20 seconds.")
    if seconds < SHORTEST or top < SILENT: return done("RERECORD_REQUIRED", "We heard almost nothing. Please sing or hum for at least two seconds.")
    if np.mean(np.abs(x) > .985 * top) > .002 and top > .9: out["warnings"].append("The recording is too loud in places. Move a little away from the microphone next time.")
    if top < .05: out["warnings"].append("The recording is very quiet. Come closer to the microphone next time.")
    x = x * min(1., .98 / top); problem = ""
    with _LOCK:                                                                           # one recording at a time: the models are shared
        try: heard = listen(x, notes) if notes else listen(x)
        except Exception as e: heard = None; problem = f"The inside check failed, so nothing was changed ({type(e).__name__}: {e})."
        if heard:
            out["chart"] = dict(times=heard["times"], f0_hz=heard["f0"], voiced_fraction=round(heard["voiced"], 3)); T = heard["notes"]; sung = heard.get("sung", T[:, 2]); out["voice_kind"] = heard.get("kind", ""); out["notes_used"], out["other_version"], out["noisy_room"] = heard.get("used", ""), heard.get("other", 0), heard.get("noisy", 0.); out["tune_certainty"] = heard.get("certain")
            if heard.get("warning"): out["warnings"].append(heard["warning"])
            if heard["talking"] >= TALKING and not sure: return done("RERECORD_REQUIRED", "This sounds like talking. Please sing or hum the tune.")
            if len(T) < 3 and not enough(x, T, reader): return done("RERECORD_REQUIRED", "We heard too few notes. Please sing or hum a little longer.")
        else: T = np.zeros((0, 3)); sung = T[:, 2]
        y, k, first, now, held = x, np.zeros(len(T)), None, None, np.zeros(len(T), bool)
        from .clean import clean
        if heard:
            try:
                from .repair import repair
                z = x
                if PAUSES:
                    try:
                        from .pauses import quiet
                        z = quiet(x, SR, T); a, b = reader(x), reader(z); good = lambda r: int((np.abs(errors(r, T)) <= .05).sum()); out["pauses"] = dict(silent=round(float(((z == 0) & (x != 0)).mean()), 3), notes_before=len(a), notes_after=len(b), kept=good(b) >= good(a))
                        if not out["pauses"]["kept"]: z = x
                    except Exception as e: z = x; out["warnings"].append(f"The pauses were not made silent ({type(e).__name__}).")
                y = z
                if len(T): y, k, first, now = shape(z, T, reader)
                try: y, k, held, now, *_ = repair(z, T, reader, y, k, now, **(dict(border=0.) if CENTRE and notes == "meant" and heard.get("certain") else {})) if len(T) else (y, k, held, now)
                except Exception as e: problem = f"Notes could not be steadied, so only the loudness was changed ({type(e).__name__}: {e})."
            except Exception as e: problem = f"The next part could not be asked, so nothing was changed ({type(e).__name__}: {e})"
        soft, how = clean(x, T); nice = soft                                              # the copy for people; the handed-on sound never sees it
        if held.any():
            try:
                from .repair import Voice, for_people
                nice = for_people(Voice(soft, SR), soft, T, held)
            except Exception as e: out["warnings"].append(f"The sound for people is without the repaired notes ({type(e).__name__}).")
        if how.startswith("failed"): out["warnings"].append("Background noise could not be removed.")
        out["noise"] = how
    if problem: out["warnings"].append(problem)
    part = folder / "accepted.part.wav"; sf.write(part, y, SR, subtype="PCM_16"); part.replace(target); sf.write(folder / "listen.wav", nice, SR, subtype="PCM_16"); sf.write(folder / "clean.wav", soft, SR, subtype="PCM_16"); db = 20 * np.log10(gain(k, T[:, 0], len(x))); n = int(((k != 0) | held).sum())
    out.update(accepted_audio=str(target), listening_audio=str(folder / "listen.wav"), accepted_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), sample_rate=SR, pitch_changed=bool(held.any()), timing_changed=False, part_changed=round(float((db < -1).mean()), 4),
               changes=[dict(at=round(float(s), 3), side="before" if v < 0 else "after", softer_db=round((DB_B if v < 0 else DB_A) * abs(float(v)), 1)) for s, v in zip(T[:, 0], k) if v],
               steadied=[dict(at=round(float(s), 3), seconds=round(float(d), 3), moved_semitones=round(float(np.round(q) - o), 2)) for (s, d, q), o, h in zip(T, sung, held) if h],
               private=dict(inside_notes=T.round(4).tolist(), sung_pitch=np.round(sung, 4).tolist(), notes_chosen=int((np.round(T[:, 2]) != np.round(sung)).sum()), read_before=None if first is None else first.tolist(), read_after=None if now is None else now.tolist()))
    still = bool(out.get("pauses", {}).get("kept") and out["pauses"]["silent"] > 0)
    return done("ACCEPT_PREPARED" if n or still else "ACCEPT_UNCHANGED", f"Ready. {n} notes were made clearer for the next step." if n else "Ready. The pauses were made silent for the next step." if still else "Ready. The recording is used as it is.", problem)
