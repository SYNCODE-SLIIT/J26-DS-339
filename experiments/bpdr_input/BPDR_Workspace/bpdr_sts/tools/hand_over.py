"""Component 1: one recording in, one `accepted.wav` out (or "please record again"). Nothing else is handed over.
The file has the length, timing, pitch and voice of the recording. Only the loudness is lowered for less than a tenth of a second at some note changes, so that the
next part's FIXED note reader starts those notes at the right time (method and tests: PLAN.md, LOUDNESS SHAPING).
Our own notes are used inside only, to know where notes change; they stay in the private report.  python tools/hand_over.py IN.wav FOLDER"""
import hashlib, json, sys, tempfile
from math import gcd
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools"), str(R.parents[3] / "src")]
VERSION = "component1-hand-over-1.1.1"; SR = 22050; LONGEST = 20.; BEFORE, AFTER, DB_B, DB_A, ROUNDS, NEAR = .09, .07, 18., 12., 2, .25

def next_reader(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """What Vishwa's unchanged analyze_vocal reads: rows of start, length, semitone"""
    from melody_understanding.pipeline import analyze_vocal
    with tempfile.TemporaryDirectory() as d: p = Path(d) / "accepted.wav"; sf.write(p, x, sr, subtype="PCM_16"); r = analyze_vocal(p, trim=False)[0]
    return np.array([[n["onset_s"], n["duration_s"], n["pitch_midi"]] for n in r["notes"]], float).reshape(-1, 3)

def gain(k: np.ndarray, on: np.ndarray, n: int, sr: int = SR) -> np.ndarray:
    """One knob for each note change, -1..1. Below 0: softer just before it; above 0: softer just after it"""
    t = np.arange(int(n / sr / .002) + 2) * .002; g = np.zeros(len(t))
    for v, s in zip(k, on):
        if v: a, b, d = (s - BEFORE, s, DB_B) if v < 0 else (s, s + AFTER, DB_A); g = np.minimum(g, -d * abs(v) * np.clip(np.minimum((t - a + .01) / .02, (b - t + .01) / .02), 0, 1))
    return 10 ** (np.interp(np.arange(n) / sr, t, g) / 20)

def errors(notes: np.ndarray, T: np.ndarray) -> np.ndarray:
    """How late (+) or early (-) the reader starts each inside note; 1 s when it is not there"""
    e = np.ones(len(T))
    for i, (s, _, q) in enumerate(T):
        j = np.flatnonzero((np.abs(notes[:, 0] - s) < NEAR) & (np.abs(notes[:, 2] - q) <= .8)) if len(notes) else []
        if len(j): d = notes[j, 0] - s; e[i] = d[np.argmin(np.abs(d))]
    return e

def shape(x: np.ndarray, T: np.ndarray, reader: Callable[[np.ndarray], np.ndarray] = next_reader):
    """T: inside notes (start, length, sung pitch). Returns the sound, the knobs, and what the reader read before and after"""
    first = reader(x); e = e0 = errors(first, T); k = np.zeros(len(T)); best, kb = np.abs(e0), k.copy(); ok = lambda r: float(np.mean(np.abs(errors(r, T)) <= .05))
    for _ in range(ROUNDS):
        k = np.where(np.abs(e) < 1, np.clip(k - .7 * np.where(np.abs(e) > .015, e, 0) / .06, -1, 1), kb); e = errors(reader(x * gain(k, T[:, 0], len(x))), T); up = np.abs(e) < best; best, kb = np.where(up, np.abs(e), best), np.where(up, k, kb)
    kb[np.abs(e0) - best < .01] = 0; y = x * gain(kb, T[:, 0], len(x)); now = reader(y); worse = np.abs(errors(now, T)) > np.abs(e0) + .005
    if worse.any(): kb[worse] = 0; y = x * gain(kb, T[:, 0], len(x)); now = reader(y)
    return (y, kb, first, now) if ok(now) > ok(first) else (x, kb * 0, first, first)

def inside_notes(x: np.ndarray, sr: int):
    """Our own reading, used inside only: rows of start, length, sung pitch; and what kind of voice it is"""
    import torch, voice_package as V
    from bpdr_sts import hum_reader as H, voice_kind
    from bpdr_sts.decomposition import extract_f0_independent
    from bpdr_sts.note_repair import frame_energy_db
    from bpdr_sts.preprocess import preprocess_universal_vocal
    z, _ = preprocess_universal_vocal(x.astype(np.float32), sr); t, f, v = extract_f0_independent(z, sr)[:3]; db = frame_energy_db(z, sr, t); kind = V.heard(voice_kind.tell(z, sr, t, f, v))
    with torch.no_grad(): X = torch.from_numpy(H.features(z, sr, t, f, v))[None]; F = V.finders(); P = np.mean([torch.sigmoid(M(X))[0].numpy() for M, _ in F], 0)
    N = H.with_pitch(H.to_notes(P[:, 0], P[:, 1], float(np.mean([c for _, c in F]))), t, f, v, db); return np.array([[n["on"], n["off"] - n["on"], n["cents"] / 100 + 69] for n in N], float).reshape(-1, 3), kind

def prepare(source: Path, folder: Path, reader: Callable[[np.ndarray], np.ndarray] = next_reader, singing_too: bool = False) -> Dict[str, Any]:
    """Writes folder/accepted.wav and folder/component1_report.json. `accepted_audio` is None when the person should record again.
    Only humming is changed: the test on trained singers did not reach its goal (PLAN.md, 26 December), so singing goes on as it is unless singing_too is set."""
    source, folder = Path(source), Path(folder); folder.mkdir(parents=True, exist_ok=True); out: Dict[str, Any] = dict(version=VERSION, accepted_audio=None, reason="")
    def done(status: str, message: str, reason: str = "") -> Dict[str, Any]:
        out.update(handoff_status=status, message=message, reason=reason or ("" if status.startswith("ACCEPT") else message)); (folder / "component1_report.json").write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8"); return out
    try: raw, sr = sf.read(source, dtype="float64", always_2d=True); out["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    except Exception as e: return done("TECHNICAL_FAILURE", "We could not open this sound file.", type(e).__name__)
    if not raw.size or not np.isfinite(raw).all(): return done("TECHNICAL_FAILURE", "This sound file is empty or damaged.")
    x = raw[:, int(np.argmax((raw ** 2).mean(0)))]; seconds = len(x) / sr
    if seconds > LONGEST + .05: return done("RERECORD_REQUIRED", "Please keep it under 20 seconds.")
    if seconds < 2 or float(np.abs(x).max()) < .003: return done("RERECORD_REQUIRED", "We heard almost nothing. Please sing or hum for at least two seconds.")
    if sr != SR: from scipy.signal import resample_poly; g = gcd(int(sr), SR); y = resample_poly(x, SR // g, int(sr) // g); n = round(len(x) * SR / sr); x = np.pad(y, (0, max(0, n - len(y))))[:n]
    top = float(np.abs(x).max()); x = x * min(1., .98 / top); T, kind = inside_notes(x, SR); out["voice"] = kind["kind"]
    if kind["kind"] == "speech": return done("RERECORD_REQUIRED", "This sounds like talking. Please sing or hum the tune.")
    if len(T) < 3: return done("RERECORD_REQUIRED", "We heard too few notes. Please sing or hum a little longer.")
    note = ""; first = now = np.zeros((0, 3)); leave = kind["kind"] == "singing" and not singing_too
    try: y, k, first, now = (x, np.zeros(len(T)), first, now) if leave else shape(x, T, reader)
    except Exception as e: y, k, note = x, np.zeros(len(T)), f"The reader could not be asked, so nothing was changed ({type(e).__name__})."
    db = 20 * np.log10(gain(k, T[:, 0], len(x))); p = folder / "accepted.wav"; sf.write(p, y, SR, subtype="PCM_16"); n = int((k != 0).sum())
    out.update(accepted_audio=str(p), accepted_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), sample_rate=SR, seconds=len(y) / SR, changes=[dict(at=round(float(s), 3), side="before" if v < 0 else "after", softer_db=round((DB_B if v < 0 else DB_A) * abs(float(v)), 1)) for s, v in zip(T[:, 0], k) if v], part_changed=round(float((db < -1).mean()), 4), pitch_changed=False, timing_changed=False, private=dict(inside_notes=T.round(4).tolist()))
    if not note and not leave: out["private"].update(read_before=first.tolist(), read_after=now.tolist())
    return done("ACCEPT_PREPARED" if n else "ACCEPT_UNCHANGED", f"Ready. {n} note changes were made a little softer." if n else "Ready. The recording is used as it is.", note or ("Singing is handed on as it is." if leave else ""))

if __name__ == "__main__": q = prepare(Path(sys.argv[1]), Path(sys.argv[2])); print(json.dumps({k: v for k, v in q.items() if k not in ("private", "changes")}, indent=1))
