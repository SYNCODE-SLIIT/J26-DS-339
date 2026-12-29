"""Launch-grade Starlette Interactive Vocal Studio & Examiner Verification Server for BPDR-STS v3."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import re
import socket
import sys
import threading
import time
import uuid
import webbrowser
from typing import Any, Dict, List, Optional

import anyio
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
import uvicorn

WORKSPACE = Path(__file__).resolve().parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
WEB_HTML = BPDR_STS_ROOT / "web" / "index.html"
RESULTS_DIR = BPDR_STS_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
LIVE_TRY_DIR = RESULTS_DIR / "live_try"

sys.path.insert(0, str(BPDR_STS_ROOT / "src"))
from bpdr_sts.downstream import (  # noqa: E402
    REPO_ROOT,
    _infer_major_tonic,
    _label_to_pcs,
    _tile_to_sixteen_bars,
    extract_notes_from_audio,
)
from bpdr_sts.genre_profiles import GENRE_PROFILES, get_genre_profile  # noqa: E402
from bpdr_sts.pipeline import process_vocal_file  # noqa: E402
from bpdr_sts.song_maker import STYLES, make_song  # noqa: E402

SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.wav$")
SAFE_FIGURE = re.compile(r"^[A-Za-z0-9_.-]+\.(png|pdf)$")
SAFE_HEX = re.compile(r"^[0-9a-f]{12,32}$")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

AUDIO_DIRS = {
    "note_repair": RESULTS_DIR / "note_repair" / "samples",
    "hum_tune": RESULTS_DIR / "hum_tune" / "samples",
    "song_maker": RESULTS_DIR / "song_maker" / "samples",
    "phase7_beatgrid": RESULTS_DIR / "phase7_beatgrid" / "samples",
    "phase6_hivd": RESULTS_DIR / "phase6_hivd" / "samples",
    "phase5_v3": RESULTS_DIR / "phase5_v3" / "samples",
    "phase4_v2_1": RESULTS_DIR / "phase4_v2_1" / "samples",
    "phase4_v2": RESULTS_DIR / "phase4_v2" / "samples",
    "phase4": RESULTS_DIR / "phase4" / "samples",
    "phase2b": RESULTS_DIR / "phase2b" / "samples",
    "phase0": RESULTS_DIR / "phase0",
    "phase3_speech": RESULTS_DIR / "phase3" / "speech_demo",
    "examples": WORKSPACE / "results" / "studio" / "examples",
}


def _midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def _synthesize_warm_chord_pad(
    chords: List[Dict[str, Any]],
    n_samples: int,
    sr: int,
) -> np.ndarray:
    """Synthesize a warm, non-intrusive electric-piano/pad accompaniment using numpy + scipy."""
    pad = np.zeros(n_samples, dtype=np.float64)
    total_s = n_samples / float(sr)

    for ch in chords:
        st = max(0.0, float(ch.get("start_s", 0.0)))
        en = min(total_s, float(ch.get("end_s", 0.0)))
        if en - st < 0.04 or st >= total_s:
            continue

        pcs = _label_to_pcs(str(ch.get("label", "")))
        if not pcs:
            continue

        i0 = int(round(st * sr))
        i1 = min(n_samples, int(round(en * sr)))
        seg_len = i1 - i0
        if seg_len < 16:
            continue

        t = np.arange(seg_len, dtype=np.float64) / float(sr)
        atk = min(0.06, 0.25 * (en - st))
        rel = min(0.12, 0.35 * (en - st))
        env = np.ones(seg_len, dtype=np.float64)
        n_atk = max(1, int(round(atk * sr)))
        n_rel = max(1, int(round(rel * sr)))
        env[:n_atk] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_atk)))
        env[-n_rel:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_rel)))
        env *= 0.55 + 0.45 * np.exp(-t / 1.4)

        root_pc = pcs[0]
        bass_midi = 36 + root_pc if root_pc >= 5 else 48 + root_pc
        voicing = [bass_midi] + [48 + pc if pc >= 5 else 60 + pc for pc in pcs]

        seg = np.zeros(seg_len, dtype=np.float64)
        for idx_v, m in enumerate(voicing):
            f0 = _midi_to_hz(m)
            weight = 0.42 if idx_v == 0 else (0.30 / max(1, len(pcs)))
            detune = 2.0 ** (3.5 / 1200.0)
            tone = (
                0.55 * np.sin(2.0 * np.pi * f0 * t)
                + 0.22 * np.sin(2.0 * np.pi * (f0 * detune) * t + 0.4)
                + 0.22 * np.sin(2.0 * np.pi * (f0 / detune) * t + 1.1)
                + 0.16 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
                + 0.06 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
            )
            seg += weight * tone

        pad[i0:i1] += seg * env

    nyq = 0.5 * sr
    cutoff = min(1400.0, nyq * 0.85)
    if cutoff > 80.0:
        sos = butter(4, cutoff / nyq, btype="low", output="sos")
        pad = sosfilt(sos, pad)
    return pad.astype(np.float32)


def render_vocal_with_chords(
    vocal_wav_path: Path,
    out_wav_path: Path,
    bpm: float = 100.0,
    genre: str = "pop",
    tonic_pc: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Run read-only Pasan + Rahul adapters on vocal_wav_path and render Vocal + Warm Chords."""
    if not vocal_wav_path.is_file():
        return None
    try:
        vocal, sr = sf.read(vocal_wav_path, dtype="float32")
        if vocal.ndim > 1:
            vocal = np.mean(vocal, axis=1)
        vocal = np.asarray(vocal, dtype=np.float32)
        if len(vocal) < int(sr * 0.25):
            return None

        notes = extract_notes_from_audio(vocal, int(sr))
        if not notes:
            return None
        if tonic_pc is None:
            tonic_pc = _infer_major_tonic(notes)

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from pp1_demo.adapters import pasan, rahul
        from pp1_demo.contracts import Settings, beat_grid

        tiled, total = _tile_to_sixteen_bars(notes, bpm)
        settings = Settings(tonic_pc=tonic_pc, bpm=bpm, genre=genre)
        beats = [dict(b, meter=4) for b in beat_grid(total, settings)]
        plan = pasan.predict(tiled, beats, settings)
        refined = rahul.predict(tiled, plan["chords"], settings)
        chords = refined["chords"]

        pad = _synthesize_warm_chord_pad(chords, len(vocal), int(sr))
        vocal_rms = float(np.sqrt(np.mean(vocal.astype(np.float64) ** 2) + 1e-12))
        pad_rms = float(np.sqrt(np.mean(pad.astype(np.float64) ** 2) + 1e-12))
        if pad_rms > 1e-6:
            target_pad_rms = vocal_rms * (10.0 ** (-11.0 / 20.0))
            pad = pad * float(target_pad_rms / pad_rms)

        mix = vocal.astype(np.float64) + pad.astype(np.float64)
        peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
        if peak > 0.92:
            mix = mix * (0.92 / peak)
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_wav_path, mix.astype(np.float32), int(sr), subtype="PCM_24")

        dur_s = len(vocal) / float(sr)
        visible_chords = [ch["label"] for ch in chords if float(ch.get("start_s", 0.0)) < dur_s]
        return {
            "inferred_tonic_pc": tonic_pc,
            "n_chords": len(visible_chords),
            "chords": visible_chords[:16],
        }
    except Exception:
        return None


def _ensure_combined_preview(group_dir: Path, vocal_name: str = "test_0_bpdr_sts.wav", out_name: str = "test_0_combined.wav") -> None:
    """Ensure combined.wav exists and is up-to-date whenever vocal_name exists."""
    vocal_path = group_dir / vocal_name
    out_path = group_dir / out_name
    if not vocal_path.is_file():
        return
    if out_path.is_file() and out_path.stat().st_mtime >= vocal_path.stat().st_mtime:
        return
    render_vocal_with_chords(vocal_path, out_path)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _list_figures() -> List[Dict[str, str]]:
    if not FIGURES_DIR.is_dir():
        return []
    figs = []
    for p in sorted(FIGURES_DIR.glob("*.png")):
        pdf_p = p.with_suffix(".pdf")
        figs.append({
            "name": p.stem,
            "png_url": f"/api/figures/{p.name}",
            "pdf_url": f"/api/figures/{pdf_p.name}" if pdf_p.is_file() else "",
        })
    return figs


def _audio_groups() -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []

    def add_group(gid: str, title: str, subtitle: str, items: List[Dict[str, str]]) -> None:
        present = []
        for it in items:
            d = AUDIO_DIRS.get(it["group"])
            if d and (d / it["file"]).is_file():
                present.append({
                    "label": it["label"],
                    "tag": it.get("tag", ""),
                    "url": f"/api/audio/{it['group']}/{it['file']}",
                })
        if present:
            groups.append({"id": gid, "title": title, "subtitle": subtitle, "items": present})

    _ensure_combined_preview(AUDIO_DIRS["phase4_v2_1"])
    _ensure_combined_preview(AUDIO_DIRS["phase4_v2"])
    _ensure_combined_preview(AUDIO_DIRS["phase4"])

    add_group(
        "hum_test_words",
        "Words from one person, tune hummed by another",
        "A test of the hum mode with two public recordings. The three versions read the same humming in different ways.",
        [{"group": "hum_tune", "file": f"test_words_{f}.wav", "label": label, "tag": tag} for f, label, tag in (
            ("words", "The words", "Input"), ("hum", "The humming", "Input"), ("close", "Almost as hummed", "Version"),
            ("clean", "Unsure notes moved", "Version"), ("song", "In the key, on the beat", "Version"))],
    )

    for clip, title in (("speech_example", "example speech"), ("nus_test", "test speech")):
        add_group(
            f"song_{clip}",
            f"Speech turned into a song ({title})",
            "The words are spoken by a real person. The tune is a known one or written by rule. It is not found in the speech.",
            [
                {"group": "song_maker", "file": f"{clip}_input.wav", "label": "Plain speech", "tag": "Input"},
                {"group": "song_maker", "file": f"{clip}_old_way.wav", "label": "Old way", "tag": "Before this work"},
                {"group": "song_maker", "file": f"{clip}_new_bright_song.wav", "label": "A new bright tune", "tag": "New"},
                {"group": "song_maker", "file": f"{clip}_new_sad_song.wav", "label": "A new sad tune", "tag": "New"},
                {"group": "song_maker", "file": f"{clip}_twinkle_song.wav", "label": "Twinkle, Twinkle", "tag": "New"},
                {"group": "song_maker", "file": f"{clip}_ode_song.wav", "label": "Ode to Joy", "tag": "New"},
            ],
        )

    for clip in ("vocadito_13", "vocadito_1", "vocadito_25", "vocadito_37"):
        add_group(
            f"note_repair_{clip}",
            f"Note repair on badly sung words ({clip})",
            "Real singing made very bad by a computer. In tests on sung words, repair did not raise the share of right notes.",
            [
                {"group": "note_repair", "file": f"{clip}_input.wav", "label": "Bad singing", "tag": "Input"},
                {"group": "note_repair", "file": f"{clip}_old_pipeline.wav", "label": "Old pipeline", "tag": "Before this work"},
                {"group": "note_repair", "file": f"{clip}_note_repair.wav", "label": "Note repair", "tag": "Key guessed"},
                {"group": "note_repair", "file": f"{clip}_note_repair_known_key.wav", "label": "Note repair", "tag": "Key known"},
            ],
        )

    add_group(
        "phase7_beatgrid_ab",
        "Phase 7: Beat-Grid-Coupled HIVD vs Phrase-HIVD vs Greedy (Exploratory · test_0)",
        "One clip. Metric bar-window HIVD with cross-bar functional chord transitions + preserved chord tones.",
        [
            {"group": "phase4_v2_1", "file": "test_0_raw_speech.wav", "label": "Raw Spoken Input", "tag": "Baseline"},
            {"group": "phase6_hivd", "file": "test_0_greedy.wav", "label": "BPDR-STS Greedy (λ=0.0)", "tag": "Greedy"},
            {"group": "phase6_hivd", "file": "test_0_hivd.wav", "label": "HIVD-Phrase (λ=1.4)", "tag": "Phrase HIVD"},
            {"group": "phase7_beatgrid", "file": "test_0_beatgrid.wav", "label": "HIVD-BeatGrid (λ=1.4)", "tag": "Beat-Grid HIVD"},
            {"group": "phase7_beatgrid", "file": "test_0_beatgrid_combined.wav", "label": "HIVD-BeatGrid + Pasan/Rahul Chords", "tag": "Full Mix"},
        ],
    )

    add_group(
        "phase6_hivd_ab",
        "Phase 6: Harmony-Implicative Vocal Decoding (HIVD) vs Greedy (Exploratory · test_0)",
        "One clip. HIVD improves the quantities it optimises (E_harm, cadences) but not independent chord-tone fit (0.62 -> 0.58, p = 0.09).",
        [
            {"group": "phase4_v2_1", "file": "test_0_raw_speech.wav", "label": "Raw Spoken Input", "tag": "Baseline"},
            {"group": "phase6_hivd", "file": "test_0_greedy.wav", "label": "BPDR-STS Greedy (λ=0.0)", "tag": "Greedy"},
            {"group": "phase6_hivd", "file": "test_0_hivd.wav", "label": "BPDR-STS + HIVD (λ=1.4)", "tag": "HIVD"},
            {"group": "phase6_hivd", "file": "test_0_hivd_combined.wav", "label": "HIVD + Pasan/Rahul Chords", "tag": "Full Mix"},
        ],
    )

    add_group(
        "phase5_v3_ab",
        "Phase 5 v3 vs v2.1 (A/B Comparison · NUS-48E test_0)",
        "Comfort-zone pitch lift, true vowel-only nucleus stretch (<=2.0x), some spoken pitch movement kept & FM vibrato vs v2.1. Naturalness has not been tested with listeners.",
        [
            {"group": "phase4_v2_1", "file": "test_0_raw_speech.wav", "label": "Raw Spoken Input", "tag": "Baseline"},
            {"group": "phase4_v2_1", "file": "test_0_bpdr_sts.wav", "label": "BPDR-STS v2.1 (Prior)", "tag": "v2.1"},
            {"group": "phase5_v3", "file": "test_0_v3_natural.wav", "label": "BPDR-STS v3 Natural (Vocal)", "tag": "Selected v3"},
            {"group": "phase5_v3", "file": "test_0_v3_combined.wav", "label": "BPDR-STS v3 + Pasan/Rahul Chords", "tag": "Full Mix v3"},
        ],
    )

    add_group(
        "phase5_v3_anybg",
        "Any-Background Rescue (Rain Noise / Music Bleed)",
        "Universal Pre-Conditioning: HDemucs vocal stem isolation + harmonic-preserving Wiener denoiser before the 3-mode gate.",
        [
            {"group": "examples", "file": "hum_rain_0db.wav", "label": "Rain Noise Input (0 dB)", "tag": "Noisy Input"},
            {"group": "phase5_v3", "file": "noisy_rain_rescued.wav", "label": "Rain Noise Rescued (v3)", "tag": "Selected Rescued"},
            {"group": "phase5_v3", "file": "music_bleed_raw.wav", "label": "Vocal + Backing Music Bleed (0 dB)", "tag": "Bleed Input"},
            {"group": "phase5_v3", "file": "music_bleed_isolated.wav", "label": "Music Bleed Isolated (HDemucs + v3)", "tag": "Selected Isolated"},
        ],
    )

    add_group(
        "phase4_v2_1_test0",
        "Phase 4 v2.1 Test (NUS-48E Held-Out Singer: test_0 · Adaptive Gateway + BPDR-STS v2.1)",
        "All methods on one clip. BPDR and Entangled do not differ significantly on any test metric. BPDR-STS v2.1 with breath attenuation, wide-leap smoothing, WORLD comparison & Pasan/Rahul chords.",
        [
            {"group": "phase4_v2_1", "file": "test_0_raw_speech.wav", "label": "Raw Spoken Input", "tag": "Baseline"},
            {"group": "phase4_v2_1", "file": "test_0_heuristic.wav", "label": "Heuristic Scale-Snap", "tag": "Rule-Based"},
            {"group": "phase4_v2_1", "file": "test_0_entangled.wav", "label": "Entangled BiGRU v2.1", "tag": "Matched"},
            {"group": "phase4_v2_1", "file": "test_0_bpdr_bigru.wav", "label": "BPDR-BiGRU v2.1", "tag": "Disentangled"},
            {"group": "phase4_v2_1", "file": "test_0_bpdr_cnn_bigru.wav", "label": "BPDR-CNN-BiGRU v2.1", "tag": "Hybrid"},
            {"group": "phase4_v2_1", "file": "test_0_bpdr_world.wav", "label": "BPDR-STS + WORLD Vocoder", "tag": "WORLD"},
            {"group": "phase4_v2_1", "file": "test_0_bpdr_sts.wav", "label": "BPDR-STS v2.1 (Vocal)", "tag": "Selected v2.1"},
            {"group": "phase4_v2_1", "file": "test_0_combined.wav", "label": "Vocal + Pasan/Rahul Chords (combined.wav)", "tag": "Full Mix"},
        ],
    )

    add_group(
        "phase4_v2_1_genres",
        "Genre-Aware Vocal Expression Showcase (Pop · Lo-fi · Gospel)",
        "Same spoken test_0 utterance rendered through different Genre Profiles (register lift, scale, vibrato, warmth).",
        [
            {"group": "phase4_v2_1", "file": "test_0_genre_pop.wav", "label": "Pop Profile (+4.5 st, Major, Bright)", "tag": "Pop"},
            {"group": "phase4_v2_1", "file": "test_0_genre_lofi.wav", "label": "Lo-fi Profile (+2.5 st, Pentatonic, Warm)", "tag": "Lo-fi"},
            {"group": "phase4_v2_1", "file": "test_0_genre_gospel.wav", "label": "Gospel Profile (+5.5 st, Rich Vibrato)", "tag": "Gospel"},
        ],
    )

    add_group(
        "phase4_v2_1_mode2",
        "Mode 2 Global Pitch-Drift Repair Demo (Vocadito Controlled Benchmark)",
        "Amateur gradual pitch drift (+120 c) un-warped with a continuous pitch correction (synthetic drift).",
        [
            {"group": "phase4_v2_1", "file": "mode2_drifted_120c.wav", "label": "Drifted Singing (+120 c)", "tag": "Drifted Input"},
            {"group": "phase4_v2_1", "file": "mode2_repaired_120c.wav", "label": "Mode 2 Drift-Repaired", "tag": "Repaired"},
        ],
    )

    add_group(
        "phase4_v2_test0",
        "Phase 4 v2 Test (NUS-48E Held-Out Singer: test_0 · BPDR-STS v2)",
        "Preserved v2 excerpts for version-over-version comparison.",
        [
            {"group": "phase4_v2", "file": "test_0_raw_speech.wav", "label": "Raw Spoken Input", "tag": "Baseline"},
            {"group": "phase4_v2", "file": "test_0_bpdr_sts.wav", "label": "BPDR-STS v2 (Vocal)", "tag": "v2"},
            {"group": "phase4_v2", "file": "test_0_combined.wav", "label": "Vocal + Pasan/Rahul Chords", "tag": "Full Mix"},
        ],
    )

    add_group(
        "do_no_harm",
        "Mode 1 Do-No-Harm Control (clean_hum.wav)",
        "Clean singing/humming passes the calibrated gateway unchanged with 0.0 sample diff.",
        [
            {"group": "examples", "file": "clean_hum.wav", "label": "Original clean_hum.wav", "tag": "Input"},
            {"group": "phase0", "file": "clean_hum_passthrough.wav", "label": "Passthrough Output", "tag": "0.0 diff"},
        ],
    )

    return groups


async def index_page(_request: Request) -> FileResponse:
    return FileResponse(WEB_HTML)


async def api_overview(_request: Request) -> JSONResponse:
    p7_bg = _read_json(RESULTS_DIR / "phase7_beatgrid" / "phase7_beatgrid_results.json")
    p6_hivd = _read_json(RESULTS_DIR / "phase6_hivd" / "phase6_hivd_results.json")
    p5_v3 = _read_json(RESULTS_DIR / "phase5_v3" / "phase5_universal_results.json")
    p4_v2_1 = _read_json(RESULTS_DIR / "phase4_v2_1" / "phase4_v2_1_results.json")
    p2c = _read_json(RESULTS_DIR / "phase2c" / "phase2c_multiseed_results.json")
    p4_v2 = _read_json(RESULTS_DIR / "phase4_v2" / "phase4_confirmatory_results.json")
    p4 = _read_json(RESULTS_DIR / "phase4" / "phase4_confirmatory_results.json")
    p3 = _read_json(RESULTS_DIR / "phase3" / "phase3_do_no_harm_latency.json")
    p2b = _read_json(RESULTS_DIR / "phase2b" / "phase2b_ablation_results.json")
    p1 = _read_json(RESULTS_DIR / "phase1" / "gate_calibration_report.json")
    groups = await anyio.to_thread.run_sync(_audio_groups)
    figures = await anyio.to_thread.run_sync(_list_figures)
    return JSONResponse({
        "audio_groups": groups,
        "figures": figures,
        "genres": {k: v.to_dict() for k, v in GENRE_PROFILES.items()},
        "phase7_beatgrid": p7_bg,
        "phase6_hivd": p6_hivd,
        "phase5_v3": p5_v3,
        "phase4_v2_1": p4_v2_1,
        "phase2c": p2c,
        "phase4_v2": p4_v2,
        "phase4": p4,
        "phase3": {k: v for k, v in p3.items() if k != "vocadito_tracks"} if p3 else None,
        "phase2b": p2b,
        "phase1_gate": {k: v for k, v in p1.items() if k != "vocadito_tracks"} if p1 else None,
    })


async def api_dashboard(_request: Request) -> JSONResponse:
    data = _read_json(RESULTS_DIR / "dashboard" / "dashboard_data.json")
    if data is None:
        return JSONResponse({"error": "Run tools/build_dashboard.py first."}, status_code=404)
    return JSONResponse(data)


async def api_figures(request: Request) -> Any:
    filename = request.path_params["filename"]
    if not SAFE_FIGURE.fullmatch(filename):
        return JSONResponse({"error": "Invalid figure filename"}, status_code=404)
    target = (FIGURES_DIR / filename).resolve()
    if not FIGURES_DIR.is_dir() or target.parent != FIGURES_DIR.resolve() or not target.is_file():
        return JSONResponse({"error": "Figure not found"}, status_code=404)
    media = "image/png" if filename.endswith(".png") else "application/pdf"
    return FileResponse(target, media_type=media, headers={"Cache-Control": "no-store"})


async def api_audio(request: Request) -> Any:
    group = request.path_params["group"]
    filename = request.path_params["filename"]
    if not SAFE_NAME.fullmatch(filename):
        return JSONResponse({"error": "Invalid filename"}, status_code=404)

    if group.startswith("live_"):
        sid = group[5:]
        if not SAFE_HEX.fullmatch(sid):
            return JSONResponse({"error": "Invalid session"}, status_code=404)
        base = LIVE_TRY_DIR / sid
    else:
        base = AUDIO_DIRS.get(group)
        if base is None:
            return JSONResponse({"error": "Unknown audio group"}, status_code=404)

    target = (base / filename).resolve()
    if target.parent != base.resolve() or not target.is_file():
        return JSONResponse({"error": "Audio file not found"}, status_code=404)
    return FileResponse(target, media_type="audio/wav", headers={"Cache-Control": "no-store"})


async def api_try(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Please upload a WAV audio file under field 'file'."}, status_code=400)
    raw = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "File exceeds 25 MB limit."}, status_code=413)

    genre_raw = str(form.get("genre", "pop") or "pop")
    profile = get_genre_profile(genre_raw)
    focus_raw = str(form.get("harmonic_focus", "balanced") or "balanced").strip().lower()
    if focus_raw not in ("natural", "balanced", "tight"):
        focus_raw = "balanced"
    intent = str(form.get("intent", "auto") or "auto").strip().lower()
    if intent not in ("auto", "singing", "speaking"):
        return JSONResponse({"error": "Unknown intent."}, status_code=400)
    key_match = re.fullmatch(r"(\d{1,2}):(major|minor)", str(form.get("key", "") or ""))
    key_hint = (int(key_match.group(1)) % 12, key_match.group(2)) if key_match else None

    sid = uuid.uuid4().hex[:16]
    sess_dir = LIVE_TRY_DIR / sid
    sess_dir.mkdir(parents=True, exist_ok=True)
    in_wav = sess_dir / "original.wav"
    in_wav.write_bytes(raw)

    try:
        res = await anyio.to_thread.run_sync(
            lambda: process_vocal_file(in_wav, sess_dir, genre=profile.name, harmonic_focus=focus_raw,
                                       intent=intent, key_hint=key_hint)
        )
    except Exception as exc:
        return JSONResponse({"error": f"Could not process audio: {exc}"}, status_code=400)

    res["original_url"] = f"/api/audio/live_{sid}/original.wav"
    if res.get("accepted_audio"):
        res["accepted_url"] = f"/api/audio/live_{sid}/accepted.wav"
        comb_path = sess_dir / "combined.wav"
        # Chords follow the key used for note repair; a minor key uses its relative major.
        rep = res.get("note_repair") or {}
        tonic = None if rep.get("key_pc") is None else (rep["key_pc"] + (3 if rep["key_mode"] == "minor" else 0)) % 12
        comb_info = await anyio.to_thread.run_sync(
            lambda: render_vocal_with_chords(
                Path(res["accepted_audio"]), comb_path, bpm=profile.bpm, genre=profile.name, tonic_pc=tonic
            )
        )
        res["combined_url"] = f"/api/audio/live_{sid}/combined.wav" if comb_info is not None else None
        res["combined_chords"] = comb_info
    else:
        res["accepted_url"] = None
        res["combined_url"] = None
    return JSONResponse(res)


def _load_voice(path: Path, what: str) -> Any:
    from bpdr_sts.decomposition import extract_f0_independent
    from bpdr_sts.preprocess import preprocess_universal_vocal

    x, sr = sf.read(path, dtype="float32")
    x = (x if x.ndim == 1 else x.mean(axis=1))[: int(20 * sr)]
    if len(x) < sr or float(np.abs(x).max()) < 0.003:
        raise ValueError(f"We heard almost nothing. Please {what} louder, for at least two seconds.")
    x, _ = preprocess_universal_vocal(x, int(sr))
    return (x, int(sr), *extract_f0_independent(x, sr)[:3])


def _song_job(sess_dir: Path, style: str, seed: int) -> Dict[str, Any]:
    from bpdr_sts.decomposition import extract_disentangled_prosody

    t0 = time.perf_counter()
    x, sr, t, f0, voiced = _load_voice(sess_dir / "original.wav", "speak")
    p = extract_disentangled_prosody(x, sr, t, f0, voiced)
    made = make_song(x, int(sr), t, f0, voiced, p["spans"], p["speaker_median_hz"], style, seed) if p["spans"] else None
    if made is None:
        raise ValueError("We found too few words. Please speak one or two full sentences.")
    sf.write(sess_dir / "voice.wav", made["voice"], sr, subtype="PCM_16")
    sf.write(sess_dir / "song.wav", made["song"], sr, subtype="PCM_16")
    (sess_dir / "score.json").write_text(json.dumps(made["score"], indent=1), encoding="utf-8")
    return dict(made["score"], latency_s=round(time.perf_counter() - t0, 2))


# ---- hum the tune, then pick from three versions. Files of one try: hum_<k>.wav, tune_<k>.json, v<k>_<number>.wav; every answer goes to choices.json.
_WORDS: "OrderedDict[str, Any]" = OrderedDict()
_WORDS_LOCK = threading.Lock()


def _words(sid: str) -> Any:
    from bpdr_sts.decomposition import extract_disentangled_prosody
    from bpdr_sts.hum_tune import Words

    with _WORDS_LOCK:
        if sid not in _WORDS:
            x, sr, t, f0, voiced = _load_voice(LIVE_TRY_DIR / sid / "original.wav", "speak")
            p = extract_disentangled_prosody(x, sr, t, f0, voiced)
            _WORDS[sid] = Words(x, sr, t, f0, voiced, p["spans"], p["speaker_median_hz"])
            while len(_WORDS) > 4:
                _WORDS.popitem(last=False)
        _WORDS.move_to_end(sid)
        return _WORDS[sid]


def _start_midi(hz: float) -> int:
    """A comfortable home note, two semitones above the usual speaking or humming height."""
    return int(np.clip(round(71 + 12 * np.log2(hz / 440)), 43, 67))


def _read_guide(raw: str) -> Optional[Dict[str, Any]]:
    """The starting chord and count the page played. None when it was off."""
    if not raw:
        return None
    try:
        g = json.loads(raw)
        out = dict(key_pc=int(g["key_pc"]), mode=str(g["mode"]), tempo_bpm=float(g["tempo_bpm"]), first_beat_s=float(g["first_beat_s"]))
    except (KeyError, TypeError, ValueError):
        raise ValueError("That request was not understood.")
    if not (0 <= out["key_pc"] < 12 and out["mode"] in ("major", "minor") and 50 <= out["tempo_bpm"] <= 160 and 0 <= out["first_beat_s"] <= 3):
        raise ValueError("That request was not understood.")
    return out


def _hum_job(sid: str, k: int, guide: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from bpdr_sts.hum_tune import KINDS, hum_notes, read_hum, render, same_tune
    from bpdr_sts.note_repair import frame_energy_db

    t0 = time.perf_counter()
    d, w = LIVE_TRY_DIR / sid, _words(sid)
    y, sr, t, f0, voiced = _load_voice(d / f"hum_{k}.wav", "hum")
    tune = read_hum(hum_notes(t, f0, voiced, frame_energy_db(y, sr, t)), guide=guide)
    order: List[str] = []
    for kind in KINDS:
        if not any(same_tune(tune["versions"][kind], tune["versions"][o]) for o in order):
            order.append(kind)
    np.random.default_rng().shuffle(order)      # the person must not be able to guess which version is which
    for i, kind in enumerate(order, 1):
        sf.write(d / f"v{k}_{i}.wav", render(w, tune, kind)["song"], w.sr, subtype="PCM_16")
    (d / f"tune_{k}.json").write_text(json.dumps(dict(tune, order=order, guide=guide)), encoding="utf-8")
    return dict(id=sid, attempt=k, followed=tune["followed"] and {x: tune["followed"][x] for x in ("key", "beat")}, hum_notes=len(tune["versions"]["clean"]), syllables=len(w.syl), hum_url=f"/api/audio/live_{sid}/hum_{k}.wav",
                versions=[dict(number=i, url=f"/api/audio/live_{sid}/v{k}_{i}.wav") for i in range(1, len(order) + 1)], latency_s=round(time.perf_counter() - t0, 2))


def _pick_job(sid: str, k: int, number: int, edits: Dict[int, int]) -> Dict[str, Any]:
    from bpdr_sts.hum_tune import render

    d = LIVE_TRY_DIR / sid
    tune = json.loads((d / f"tune_{k}.json").read_text(encoding="utf-8"))
    if number > len(tune["order"]):
        raise ValueError("Unknown version.")
    kind = tune["order"][number - 1] if number else "none"
    if any(i >= len(tune["versions"]["clean"]) for i in edits):
        raise ValueError("Unknown note.")
    made = render(_words(sid), tune, kind, edits) if number else None
    log = _read_json(d / "choices.json") or []
    log.append(dict(attempt=k, number=number, version=kind, shown=tune["order"], edits={str(i): v for i, v in edits.items()}, time=time.strftime("%Y-%m-%dT%H:%M:%S")))
    (d / "choices.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    if made is None:
        return dict(id=sid, attempt=k, number=0)
    for name in ("voice", "song"):
        sf.write(d / f"{name}.wav", made[name], _words(sid).sr, subtype="PCM_16")
    (d / "score.json").write_text(json.dumps(made["score"], indent=1), encoding="utf-8")
    base = f"/api/audio/live_{sid}"
    return dict(id=sid, attempt=k, number=number, score=made["score"], song_url=f"{base}/song.wav", voice_url=f"{base}/voice.wav")


async def api_hum(request: Request) -> JSONResponse:
    """step=words (file) -> id; step=hum (id, file) -> versions; step=pick (id, attempt, number, edits) -> the song. number 0 means "none of these"."""
    form = await request.form()
    step, sid, upload = str(form.get("step", "")), str(form.get("id", "") or ""), form.get("file")
    if step not in ("words", "hum", "pick"):
        return JSONResponse({"error": "Unknown step."}, status_code=400)
    if step != "words" and (not SAFE_HEX.fullmatch(sid) or not (LIVE_TRY_DIR / sid / "original.wav").is_file()):
        return JSONResponse({"error": "Your words are no longer here. Please record them again."}, status_code=404)
    raw = b""
    if step != "pick":
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "Please record or choose a file first."}, status_code=400)
        raw = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            return JSONResponse({"error": "File exceeds 25 MB limit."}, status_code=413)
    try:
        if step == "words":
            sid = uuid.uuid4().hex[:16]
            (LIVE_TRY_DIR / sid).mkdir(parents=True, exist_ok=True)
            (LIVE_TRY_DIR / sid / "original.wav").write_bytes(raw)
            w = await anyio.to_thread.run_sync(_words, sid)
            return JSONResponse(dict(id=sid, syllables=len(w.syl), start_midi=_start_midi(w.median_hz), original_url=f"/api/audio/live_{sid}/original.wav"))
        if step == "hum":
            guide = _read_guide(str(form.get("guide", "") or "")); k = 1 + len(list((LIVE_TRY_DIR / sid).glob("hum_*.wav")))
            (LIVE_TRY_DIR / sid / f"hum_{k}.wav").write_bytes(raw)
            return JSONResponse(await anyio.to_thread.run_sync(_hum_job, sid, k, guide))
        k, number, edits_raw = str(form.get("attempt", "")), str(form.get("number", "")), json.loads(str(form.get("edits", "") or "{}"))
        if not re.fullmatch(r"\d{1,3}", k) or not re.fullmatch(r"[0-3]", number) or not (LIVE_TRY_DIR / sid / f"tune_{k}.json").is_file():
            return JSONResponse({"error": "Unknown version."}, status_code=400)
        edits = {int(i): int(v) for i, v in edits_raw.items()}
        if any(i < 0 or abs(v) > 12 for i, v in edits.items()):
            return JSONResponse({"error": "Unknown note."}, status_code=400)
        return JSONResponse(await anyio.to_thread.run_sync(_pick_job, sid, int(k), int(number), edits))
    except (ValueError, AttributeError) as exc:
        text = str(exc) if type(exc).__name__ in ("ValueError", "HumError") else "That request was not understood."
        return JSONResponse({"error": text}, status_code=422)
    except Exception as exc:
        print(f"hum failed: {exc!r}", file=sys.stderr)
        return JSONResponse({"error": "Could not use this recording. Please try again."}, status_code=400)


def _voice_job(sid: str) -> Dict[str, Any]:
    from bpdr_sts.voice_kind import tell

    x, sr, t, f0, voiced = _load_voice(LIVE_TRY_DIR / sid / "original.wav", "talk, hum or sing")
    r = tell(x, sr, t, f0, voiced)
    if r["kind"] is None:
        raise ValueError("We heard too little of a voice. Please come closer to the microphone and try again.")
    p = r["chance"]["speech"]                                         # humming and singing get the same treatment, so only speech or tune matters
    hz = float(np.median(f0[np.asarray(voiced, bool) & (f0 > 0)]))
    out = dict(id=sid, kind="speech" if p >= .5 else "tune", sure=round(max(p, 1 - p), 3), start_midi=_start_midi(hz), detail=r)
    (LIVE_TRY_DIR / sid / "voice_kind.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


async def api_voice(request: Request) -> JSONResponse:
    """What is in this recording: speech or a tune? Keeps the recording, so that the next step can use its id."""
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Please record or choose a file first."}, status_code=400)
    raw = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "File exceeds 25 MB limit."}, status_code=413)
    sid = uuid.uuid4().hex[:16]
    (LIVE_TRY_DIR / sid).mkdir(parents=True, exist_ok=True)
    (LIVE_TRY_DIR / sid / "original.wav").write_bytes(raw)
    try:
        return JSONResponse(await anyio.to_thread.run_sync(_voice_job, sid))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    except Exception as exc:
        print(f"voice failed: {exc!r}", file=sys.stderr)
        return JSONResponse({"error": "Could not use this recording. Please try again."}, status_code=400)


_HEARD: Dict[str, Any] = {}                                           # the last recording and its notes, so another version is fast


def _tune_job(sid: str, key: int = 0, beat: int = 0) -> Dict[str, Any]:
    """key and beat = which of our guesses to use, 0 is the best one."""
    from bpdr_sts import reader_app
    from bpdr_sts.hum_tune import add_chords, hum_notes
    from bpdr_sts.note_repair import frame_energy_db

    t0 = time.perf_counter()
    d = LIVE_TRY_DIR / sid
    reader = reader_app.load(); tag = f"{d}{id(reader)}"; kept = _HEARD.get(tag); guess: Dict[str, Any] = {}
    if kept is None:
        x, sr, t, f0, voiced = _load_voice(d / "original.wav", "hum or sing"); db = frame_energy_db(x, sr, t); notes = reader.notes(x, sr, t, f0, voiced, db) if reader else []
        kept = (x, sr, t, f0, voiced, db, notes, reader.judge(notes) if len(notes) >= 5 else None); _HEARD.clear(); _HEARD[tag] = kept
    x, sr, t, f0, voiced, db, notes, g = kept
    if g:
        key, beat = min(key, 2), min(beat, len(g["beats"]) - 1); k, b = g["keys"][key], g["beats"][beat]
        made = add_chords(x, sr, notes, (k["key_pc"], k["mode"]), (b["tempo_bpm"], b["first_beat_s"])); guess = dict(sure_key=g["sure_key"], keys=g["keys"][:3], beats=len(g["beats"]), key=key, beat=beat)
    else:                                                             # no model file, or too few notes for the models: the older rules
        made = add_chords(x, sr, hum_notes(t, f0, voiced, db))
    made["guess"] = guess or None; better = None
    sf.write(d / "song.wav", made.pop("song"), sr, subtype="PCM_16")
    if guess:                                                         # the same voice, sung better; when this fails the person still gets the plain version
        try:
            from bpdr_sts.studio_voice import polish

            best = polish(x, sr, t, f0, voiced, notes, (k["key_pc"], k["mode"]), (b["tempo_bpm"], b["first_beat_s"]))
            sf.write(d / "better.wav", best["song"], sr, subtype="PCM_16"); better = dict(chords=best["chords"], notes_moved=int((best["moved_cents"] > 50).sum()), notes=best["notes"])
        except Exception as exc:
            print(f"studio voice failed: {exc!r}", file=sys.stderr)
    made["better"] = better
    (d / "tune_chords.json").write_text(json.dumps(made, indent=1), encoding="utf-8")
    base = f"/api/audio/live_{sid}"
    return dict(made, id=sid, better_url=f"{base}/better.wav" if better else "", song_url=f"{base}/song.wav", original_url=f"{base}/original.wav", latency_s=round(time.perf_counter() - t0, 2))


async def api_tune(request: Request) -> JSONResponse:
    """Chords for a hummed or sung recording that /api/voice already kept. The voice is not changed."""
    form = await request.form()
    sid = str(form.get("id", "") or "")
    if not SAFE_HEX.fullmatch(sid) or not (LIVE_TRY_DIR / sid / "original.wav").is_file():
        return JSONResponse({"error": "That recording is no longer here. Please record again."}, status_code=404)
    pick = [str(form.get(n, "") or "0") for n in ("key", "beat")]
    if not all(re.fullmatch(r"[0-3]", v) for v in pick):
        return JSONResponse({"error": "That request was not understood."}, status_code=400)
    try:
        return JSONResponse(await anyio.to_thread.run_sync(_tune_job, sid, *(int(v) for v in pick)))
    except (ValueError, RuntimeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    except Exception as exc:
        print(f"tune failed: {exc!r}", file=sys.stderr)
        return JSONResponse({"error": "Could not use this recording. Please try again."}, status_code=400)


async def api_song(request: Request) -> JSONResponse:
    """Speech to song. Send a file, or the id of an earlier recording to hear it with another tune."""
    form = await request.form()
    style, sid, upload = str(form.get("style", "new_bright")), str(form.get("id", "") or ""), form.get("file")
    if style not in STYLES or not re.fullmatch(r"\d{1,4}", str(form.get("seed", "0") or "0")):
        return JSONResponse({"error": "Unknown tune."}, status_code=400)
    seed = int(form.get("seed", "0") or 0)
    if sid:
        if not SAFE_HEX.fullmatch(sid) or not (LIVE_TRY_DIR / sid / "original.wav").is_file():
            return JSONResponse({"error": "That recording is no longer here. Please record again."}, status_code=404)
    else:
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "Please record or choose a file first."}, status_code=400)
        raw = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            return JSONResponse({"error": "File exceeds 25 MB limit."}, status_code=413)
        sid = uuid.uuid4().hex[:16]
        (LIVE_TRY_DIR / sid).mkdir(parents=True, exist_ok=True)
        (LIVE_TRY_DIR / sid / "original.wav").write_bytes(raw)
    try:
        score = await anyio.to_thread.run_sync(_song_job, LIVE_TRY_DIR / sid, style, seed)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    except Exception as exc:
        print(f"song failed: {exc!r}", file=sys.stderr)
        return JSONResponse({"error": "Could not make a song from this recording. Please try again."}, status_code=400)
    base = f"/api/audio/live_{sid}"
    return JSONResponse({"id": sid, "score": score, "original_url": f"{base}/original.wav", "voice_url": f"{base}/voice.wav", "song_url": f"{base}/song.wav"})


routes = [
    Route("/", index_page),
    Route("/api/overview", api_overview),
    Route("/api/dashboard", api_dashboard),
    Route("/api/figures/{filename}", api_figures),
    Route("/api/audio/{group}/{filename}", api_audio),
    Route("/api/try", api_try, methods=["POST"]),
    Route("/api/voice", api_voice, methods=["POST"]),
    Route("/api/tune", api_tune, methods=["POST"]),
    Route("/api/song", api_song, methods=["POST"]),
    Route("/api/hum", api_hum, methods=["POST"]),
]

app = Starlette(routes=routes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BPDR-STS v2.1 Interactive Vocal Studio Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8525)
    parser.add_argument("--open", action="store_true", help="open the page once the server is ready")
    args = parser.parse_args()
    LIVE_TRY_DIR.mkdir(parents=True, exist_ok=True)
    from bpdr_sts.full_speed import full_speed
    full_speed()                                                      # Windows slows programs without a window about 8 times
    url = f"http://{args.host}:{args.port}"
    with socket.socket() as probe:
        busy = probe.connect_ex((args.host, args.port)) == 0
    if busy:
        sys.exit(f"Port {args.port} is already in use. Close the other window that runs this app, then try again.")

    def open_when_ready() -> None:
        for _ in range(240):
            with socket.socket() as probe:
                if probe.connect_ex((args.host, args.port)) == 0:
                    webbrowser.open(url)
                    return
            time.sleep(0.25)

    if args.open:
        threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
