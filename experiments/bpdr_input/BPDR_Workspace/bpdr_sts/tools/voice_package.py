"""Component 1's output for the next parts: one checked package from one recording.  python tools/voice_package.py RECORDING.wav [OUT.json]
Notes of singing come from GAME (made by Team OpenVPI, not our work), notes of humming from our own finder (Test R in PLAN.md); key and beat are ESTIMATES with a chance, never silent defaults. Singing and humming are passed on as they are;
talking has no tune of its own, so no notes are invented here (status 'needs_tune'). Repeated bars are marked, so nobody mistakes them for sung ones.
New file; the app and its saved models are only read."""
from __future__ import annotations
import hashlib, json, sys, tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np, torch
R = Path(__file__).resolve().parents[1]; VERSION = "voice_package/0.5"; METRE = 4; BARS = 16; SURE = .7; LOW, HIGH = 40., 240.
if str(R / "src") not in sys.path: sys.path.insert(0, str(R / "src"))
from bpdr_sts import hum_reader as H, reader_app, voice_kind
sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_notes
OURS = "our note finder"
_F: List[Any] = []

def finders() -> List[Any]:
    """the three kept runs of the newer finder; the app's own one when they are not there"""
    if not _F:
        for p in sorted((R / "results/race").glob("finder_?.pt")): d = torch.load(p, map_location="cpu", weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); _F.append((M.eval(), float(d["cut"])))
        if not _F: a = reader_app.load(); _F.append((a.finder, a.cut))
    return _F

def to_bars(notes: Sequence[Dict[str, float]], bpm: float, first: float, metre: int = METRE, bars: int = BARS) -> Optional[Dict[str, Any]]:
    """Notes on a grid of exactly `bars` bars that starts at 0 s. A short take is repeated in whole bars, a long one is cut. None when less than one bar holds notes.
    The grid moves earlier by whole bars when somebody sings before the first beat, so that no note is lost."""
    step = 60 / bpm; bar = metre * step; on = np.array([n["on"] for n in notes]); off = np.array([n["off"] for n in notes])
    if not len(on): return None
    start = first + bar * np.floor((on.min() - first + .25 * step) / bar); have = int(max(1, np.ceil((off.max() - start - .25 * step) / bar))); used = 2 ** int(np.log2(min(have, bars))); out = []        # 1, 2, 4, 8 or 16 bars, so that the repeats fill 16 exactly
    for k in range(int(np.ceil(bars / used))):
        for i, n in enumerate(notes):
            a, b = n["on"] - start, min(n["off"] - start, used * bar)
            if a >= used * bar - 1e-6: continue
            a, b = max(a, 0.) + k * used * bar, min(b + k * used * bar, bars * bar)
            if a < bars * bar - 1e-6 and b - a > .02: out.append(dict(pitch_midi=int(n["midi"]), onset_s=round(a, 4), duration_s=round(b - a, 4), source_note=i, copy=k))
    beats = [dict(start_s=i * step, end_s=(i + 1) * step, beat_index=i, bar_number=i // metre, beat_position=i % metre + 1) for i in range(bars * metre)]
    quiet = [q for q in range(bars * metre) if not any(n["onset_s"] < (q + 1) * step - 1e-6 and n["onset_s"] + n["duration_s"] > q * step + 1e-6 for n in out)]
    return dict(notes=out, beats=beats, sung_bars=used, bars_cut=have - used, starts_at_s=round(float(start), 4), repeated=used < bars, beats_without_notes=quiet)

def problems(p: Dict[str, Any]) -> List[str]:
    """what would stop the chord planner, in words"""
    g = p.get("planner"); out = []
    if not g: return ["There is not enough music for one bar."]
    if sorted({b["bar_number"] for b in g["beats"]}) != list(range(BARS)): out.append("The grid does not have 16 bars.")
    if not LOW <= p["tempo"]["bpm"] <= HIGH: out.append("The speed is outside 40 to 240.")
    end = g["beats"][-1]["end_s"]; q = set(g["beats_without_notes"])
    if any(not (0 <= n["pitch_midi"] <= 127 and n["onset_s"] >= 0 and n["duration_s"] > 0 and n["onset_s"] + n["duration_s"] <= end + 1e-3) for n in g["notes"]): out.append("A note lies outside the grid.")
    if len(q) == BARS * METRE: out.append("No note lies on the grid.")
    return out

def louder(x: np.ndarray, sr: int, peak: float) -> Any:
    """GAME finds almost nothing in a quiet file (Test H), so it gets a louder copy"""
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d: f = Path(d) / "louder.wav"; sf.write(f, x * (.5 / peak), sr, subtype="PCM_16"); return game_notes.notes(f, 20.)

TALK_FROM, MAYBE_FROM = .95, .35   # refuse only when very sure; in between make the music and say "maybe talking" (PLAN.md, 25 December)
def heard(kind: Dict[str, Any]) -> Dict[str, Any]:
    """talking only from TALK_FROM; otherwise the more likely of humming and singing, marked maybe_talking from MAYBE_FROM"""
    c = kind["chance"]
    if not c or c["speech"] >= TALK_FROM: return dict(kind, maybe_talking=False)
    k = max(("humming", "singing"), key=c.get); return dict(kind, kind=k, sure=c[k], maybe_talking=c["speech"] >= MAYBE_FROM)

@torch.no_grad()
def make(path: Path, genre: Optional[str] = None, kind_from_user: Optional[str] = None) -> Dict[str, Any]:
    import soundfile as sf
    from bpdr_sts.decomposition import extract_f0_independent
    from bpdr_sts.note_repair import frame_energy_db
    from bpdr_sts.preprocess import preprocess_universal_vocal
    base = dict(version=VERSION, audio=dict(file=Path(path).name, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()), genre=dict(value=genre, source="user" if genre else "unknown")); no = lambda s, why: dict(base, status=s, message=why, notes=[], planner=None)
    x, sr = sf.read(path, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); whole = len(x) / sr; x = x[: int(20 * sr)]
    if len(x) < 2 * sr or float(np.abs(x).max()) < .003: return no("rejected", "We heard almost nothing. Please sing or hum louder, for at least two seconds.")
    x0, peak = x, float(np.abs(x).max()); x, _ = preprocess_universal_vocal(x, int(sr)); t, f, v = extract_f0_independent(x, sr)[:3]; db = frame_energy_db(x, sr, t); kind = heard(voice_kind.tell(x, sr, t, f, v)); what = kind_from_user or kind["kind"]; base["kind"] = dict(value=what, confidence=1. if kind_from_user else round(float(kind["sure"]), 3), source="user" if kind_from_user else "estimated", maybe_talking=kind["maybe_talking"] and not kind_from_user); base["seconds_used"] = round(len(x) / sr, 2); base["seconds_given"] = round(whole, 2)
    N, base["notes_from"], fell = [], OURS, ""
    if what == "singing":
        G = game_notes.notes(path, 20.) if peak >= .1 else louder(x0, int(sr), peak)
        if G is None: fell = "GAME could not be used, so our own finder read this singing."
        else:
            for a, b, m in G: i, j = np.searchsorted(t, [a, b]); N.append(dict(on=a, off=b, cents=100 * (m - 69), db=float(np.max(db[i:max(j, i + 1)])) if i < len(db) else -60.))
            base["notes_from"] = game_notes.NAME
    if base["notes_from"] == OURS:
        X = torch.from_numpy(H.features(x, sr, t, f, v))[None]; F = finders(); P = np.mean([torch.sigmoid(M(X))[0].numpy() for M, _ in F], 0); N = H.with_pitch(H.to_notes(P[:, 0], P[:, 1], float(np.mean([c for _, c in F]))), t, f, v, db)
    if len(N) < 5: return no("rejected", "We heard fewer than five notes. Please sing a little longer.")
    J = reader_app.load().judge(N); K, B = J["keys"], J["beats"]; m = np.array([n["cents"] for n in N]) / 100 + 69; w = np.array([min(n["off"] - n["on"], 1) for n in N]); tune = -float(np.angle((w * np.exp(2j * np.pi * m)).sum()) / (2 * np.pi))
    notes = [dict(on=round(float(n["on"]), 4), off=round(float(n["off"]), 4), midi=int(round(q + tune)), sung_midi=round(float(q), 3), loudness_db=round(float(n["db"]), 1)) for n, q in zip(N, m)]; cls = {}
    for k in K: c = (k["key_pc"] + 3 * (k["mode"] == "minor")) % 12; cls[c] = cls.get(c, 0) + k["chance"]
    top = max(cls, key=cls.get); ways = []
    for c in sorted(cls, key=cls.get, reverse=True)[:3]: k = max((q for q in K if (q["key_pc"] + 3 * (q["mode"] == "minor")) % 12 == c), key=lambda q: q["chance"]); ways.append(dict(key_pc=k["key_pc"], mode=k["mode"], chance=round(float(cls[c]), 3)))       # three keys that really sound different
    talk = what == "speech"; out = dict(base, status="needs_tune" if talk else "ready", notes=notes, tuning_semitones=round(tune, 3), key=dict(tonic_pc=K[0]["key_pc"], mode=K[0]["mode"], chance=K[0]["chance"], source="estimated", sure=J["sure_key"], others=K[1:4], choices=ways, major_tonic_pc=int(top), major_tonic_chance=round(float(cls[top]), 3)), tempo=dict(bpm=round(B[0]["tempo_bpm"], 2), first_beat_s=round(B[0]["first_beat_s"], 4), metre=METRE, chance=B[0]["chance"], source="estimated", metre_source="assumed", others=B[1:]))
    out["planner"] = to_bars(notes, B[0]["tempo_bpm"], B[0]["first_beat_s"]); out["checks"] = problems(out); quiet = len((out["planner"] or {}).get("beats_without_notes", [])); out["warnings"] = [f"{quiet} of {BARS * METRE} beats have no note."] * (quiet > BARS * METRE // 4) + ["The bars are repeated to reach 16; only the first ones were sung."] * bool(out["planner"] and out["planner"]["repeated"]) + [f"{out['planner']['bars_cut']} bar(s) at the end were left out so that the repeats fit."] * bool(out["planner"] and out["planner"]["bars_cut"]) + ["This may be talking, not a tune."] * base["kind"]["maybe_talking"] + [fell] * bool(fell) + ["The recording was cut at 20 seconds."] * (whole > 20.05) + ["We are not sure about the key."] * (not J["sure_key"]); out["message"] = "This sounds like talking, so its notes are only the melody of speech. Hum a tune for the words, or tell us if you were singing." if talk else "Ready. Key and speed are our best guesses; please confirm them." if not J["sure_key"] else "Ready."
    return out

if __name__ == "__main__":
    p = make(Path(sys.argv[1])); s = json.dumps(p, indent=1); (Path(sys.argv[2]).write_text(s, encoding="utf-8") if len(sys.argv) > 2 else None); g = p["planner"] or {}; print(json.dumps({k: p.get(k) for k in ("status", "message", "kind", "key", "tempo", "checks", "warnings")}, indent=1)); print("notes", len(p["notes"]), "| sung bars", g.get("sung_bars"), "| planner notes", len(g.get("notes", [])))
