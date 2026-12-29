"""Starlette ASGI web application for Component 1 (Active Intent Confirmation + BPDR).

Serves the static HTML/CSS/ES-module UI (`web/`) and wraps `studio.pipeline`,
`studio.room`, `studio.trim`, `studio.question_engine`, `studio.span_repair`,
`studio.confirmation`, and `studio.retention`.
"""
import argparse
import asyncio
import contextlib
import hashlib
import json
import mimetypes
import re
import shutil
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import anyio
import numpy as np
import soundfile as sf
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from ..studio import (
    beat_guess,
    boundary,
    chord_preview,
    confirmation,
    evidence as E,
    musical_context,
    pipeline,
    question_engine as qe,
    retention,
    room,
    span_repair,
    speech,
    synth,
    trim,
)
from . import sessions

WORKSPACE = Path(__file__).resolve().parents[3]
WEB_DIR = WORKSPACE / "web"
EXAMPLES_DIR = WORKSPACE / "results" / "studio" / "examples"
RESULTS_DIR = WORKSPACE / "results"

CLAIMS_LEDGER = {
    "may_claim": [
        {
            "claim": "Do-no-harm acceptance, located re-record guidance, and NFR latency compliance",
            "evidence": "0/96 sung/hummed inputs falsely rejected post-gate-fix (CP 95% upper bound 3.1%); 0 false accepts across silence (0/5: 1 real + 4 synthetic, CP<=45.1%), >2% clipping (0/6: 1 real + 5 synthetic, CP<=39.3%), speech (0/6: 2 real + 4 synthetic, CP<=39.3%), and environmental/white noise (0/8: 4 real + 4 synthetic where 2 white-noise levels were used to tune the fix, CP<=31.2%); 6/6 synthetic chant accepted; 30-run end-to-end latency p50 = 6.96 s, p95 = 10.69 s (default auto-trim, mean 16.42 s) and p50 = 6.36 s, p95 = 7.57 s, max = 8.09 s (< 30.0 s target on full 20.0 s phrases).",
            "limit": "Room-check thresholds (-55/-40 dB) are untested on real rooms; intent='sung' intentionally bypasses the speech gate (2/2 real speech accepted if forced); 7/8 2-voice polyphonic mixtures accepted (single-voice pipeline); small-n gate upper bounds are 31-45%; preservation unvalidated by human listeners (ethics parked).",
        },
        {
            "claim": "+0.134 to +0.145 note F1 over PESTO on dev and public held-out Vocadito, mostly from the note-formation rule",
            "evidence": "Dev (39 windows, 14 singers): studio_v1 0.631 [0.585, 0.676] vs PESTO 0.486 (+0.145), heuristic 0.602. Held-out (symmetric mean(A1, A2)): 15 non-training singers studio_v1 0.580 [0.517, 0.632] vs PESTO 0.444 (+0.134 [0.089, 0.175]), heuristic 0.575 (+0.011 [-0.024, +0.054] learned increment); 11 non-probe-track singers studio_v1 0.556 (+0.144 vs PESTO); 9 strictly untouched singers studio_v1 0.543 (+0.138 vs PESTO, +0.006 vs heuristic). W0a HumTrans dev_M02 (64 clips, 1 hummer, clip-level CI): provisional boundary col70 Onset F1 is 0.539 [0.521, 0.556] (pd=2..5) to 0.581 [0.556, 0.604] (pd=8; threshold-insensitive 0.3..0.7 because voicing transitions=1.0).",
            "limit": "Clean-audio learned increment CI includes 0 on both dev and held-out; ~80-92% of the gain comes from the 20 ms mel-flux + segment-median rule; W0b VocalSet pilot benchmark is withdrawn (I-30: multi-note scales invalidated file-median baseline).",
        },
        {
            "claim": "Learned boundary model is more robust than the extractor's edges under timing jitter",
            "evidence": "Note F1 under boundary jitter: studio_v1 minus extractor edges +0.050 [+0.018, +0.084]. On clean windows the difference is not distinguishable from zero.",
            "limit": "Trained on HumTrans humming, checked on Vocadito singing; development evidence only. Do not claim an onset-F1 win on clean audio.",
        },
        {
            "claim": "Reference-free blind repair of small pitch errors is information-limited (honest negative result)",
            "evidence": "Blind detection AUROC 0.62-0.64; 4 model families tie around ~10% verified repairs; R2 weight-matched control (12/12 healthy fits) fails delivery gate on dev and on 20 pooled public held-out singers under both Parselmouth (24.10-25.07 c on +25 c shifts; bpdr minus aug = -0.49 c [-0.96, -0.02], bpdr minus frame = -1.13 c [-2.21, -0.13]) and librosa control (23.87-24.98 c; -0.70 c, -1.28 c), while original-audio harm triples (3.38-3.77 c vs 1.00-1.19 c dev).",
            "limit": "BPDR's <1.2 c difference is statistically nonzero on 20 held-out singers but practically negligible (24 c MAE failure); earlier 4-view bpdr_multiview_repair_benchmark is RETRACTED (I-18 target leakage).",
        },
        {
            "claim": "Knowing the key gives the chord models better input than guessing it (RQ2a, best case)",
            "evidence": "15 held-out Vocadito singers, 19 clips, one declared run: chord agreement 0.340 vs 0.192, +0.148 [0.026, 0.310]. Asking when unsure: -0.012 [-0.042, +0.023] with 80% right simulated answers and +0.014 [-0.006, +0.047] with perfect ones, not established.",
            "limit": "The given key is also the reference key, answers are simulated and one tempo is assumed. No singer has yet recorded with the count-in. Chord quality was not measured.",
        },
        {
            "claim": "Praat/Parselmouth TD-PSOLA span repair (R-4) and AIC v0.3 development simulation",
            "evidence": "R-4 on 21 Vocadito dev files (219 spans, 201 applied): independent librosa.yin realised-shift error 1.67 c [1.28, 2.20], forced 0 c identity round-trip drift 1.61 c [1.00, 2.27] (vs librosa 0.006 c; production skips rendering when |shift| < 1.0 c), 0.0 outside-region sample diff. AIC v0.3 removes the retracted 7.47 c constant (uses 1.67 c), scores boundary Note F1 symmetrically vs mean(A1, A2), and runs the frozen v2.3 stopping_rule once (50 ms, per-fold tau): at K=3 it asks 1.89 questions per window instead of 3.00 (reduction 1.11 [0.64, 1.56]) for a Note F1 change of -0.0040 [-0.0083, -0.0005]; the non-inferiority bound (-0.01) is met only narrowly. The earlier v2.2 T2 run is void.",
            "limit": "Parselmouth shows no acoustic advantage over librosa (-0.31 c YIN [-0.71, +0.19], -4.1 Hz centroid [-22.6, +14.7]) and is chosen solely for Proposal p. 26 compliance; internal PESTO reduction (32.56 c) is circular and not a headline metric. AIC T2: development windows only (Vocadito, 14 singers, selection-contaminated), oracle listener who never errs, scored against mean(A1, A2). The Note F1 loss is real (about 45% of the K=3 gain; 56% of the gain is kept). It is lowest-confidence plus a 10% false-ask threshold (about 20% recall of true boundaries), so no value-of-information claim, and no claim about real users, harm, or pitch questions. Human pilot and blinded listening deferred while ethics is parked. Downstream pipeline impact requires teammate adoption of sidecar/intent_map.",
        },
    ],
    "do_not_claim": [
        "That the Transformer repairs pitch.",
        "That BPDR beat the controls.",
        "That R1 works (untested / NO-GO on span-median shift).",
        "That the frame-length gain holds beyond 21 development files.",
        "That the component rescues any input.",
        "\"+110%\" (confounds frame-length effect 4096->2048 with learned model gain).",
        "\"0% harmful distortion, guaranteed\" (the earlier 0.0 was a constant; the v0.2 rate is measured against a simulated noisy listener only).",
        "That EIG question selection beats the simple lowest-confidence rule.",
        "That trust_curve is calibrated (its values are hand-set heuristics).",
        "That BPDR's custom loss terms caused the boundary gain (frame_only achieves equivalent accuracy).",
        "That the gate rejects 2-voice or polyphonic mixtures (7/8 two-voice mixtures accepted; solo monophonic input assumed).",
        "VocalSet W0b natural-deviation or injection-realism numbers (withdrawn under I-30 because pilot files were multi-note scales).",
        "That Parselmouth TD-PSOLA is acoustically superior to librosa phase-vocoder (selected solely for Proposal p. 26 compliance; 1.61 c forced 0 c round-trip drift vs 0.006 c).",
        "That AIC improves the live pipeline before Vishwa/Pasan adopt confirmed_boundary and trust_curve.",
        "Any human-user benefit before an ethics-approved human pilot.",
    ],
}


def _json_err(msg: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=status_code)


MAX_UPLOAD_BYTES = 25 * 1024 * 1024   # a 20 s phrase is under 8 MB even as 48 kHz stereo float; longer files are trimmed
MAX_ROOM_BYTES = 4 * 1024 * 1024
_MULTIPART_OVERHEAD = 64 * 1024


def _too_large(request: Request, limit: int) -> Optional[JSONResponse]:
    """Reject oversized bodies from the Content-Length header before the multipart parser buffers them."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + _MULTIPART_OVERHEAD:
        mb = limit // (1024 * 1024)
        return _json_err(f"That file is too large. The limit is {mb} MB; try a shorter recording.", 413)
    return None


def _scrub_paths(obj: Any) -> Any:
    """Never send this machine's absolute folder names to the browser (privacy; paths become workspace-relative)."""
    roots = {str(WORKSPACE), str(WORKSPACE).replace("\\", "/")}

    def fix(v: Any) -> Any:
        if isinstance(v, str):
            for r in roots:
                v = v.replace(r + "\\", "").replace(r + "/", "")
            return v
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fix(x) for x in v]
        return v

    return fix(obj)


# Only audio and the hand-off sidecar are downloadable. session.json (paths, consent, verdict) never is.
SERVABLE_FILE = re.compile(r"^(?:prepared/)?[A-Za-z0-9_.-]+\.wav$|^prepared/sidecar\.json$")

UNREADABLE_AUDIO = "That file could not be read as audio. Please use a WAV recording."


async def _read_limited(upload: Any, limit: int) -> Optional[bytes]:
    data = await upload.read(limit + 1)
    return None if len(data) > limit else data


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _waveform_envelope(x: np.ndarray, n_bins: int = 220) -> List[Dict[str, float]]:
    if len(x) == 0:
        return []
    n_bins = min(n_bins, len(x))
    edges = np.linspace(0, len(x), n_bins + 1, dtype=int)
    env = []
    for i in range(n_bins):
        seg = x[edges[i] : edges[i + 1]]
        if len(seg) == 0:
            env.append({"min": 0.0, "max": 0.0})
        else:
            env.append({"min": round(float(np.min(seg)), 4), "max": round(float(np.max(seg)), 4)})
    return env


def _file_range_response(request: Request, file_path: Path) -> Response:
    if not file_path.is_file():
        return _json_err("File not found", 404)
    total = file_path.stat().st_size
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    range_header = request.headers.get("range")
    if range_header:
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header.strip())
        if not m:
            return _json_err("Unsupported byte range", 416)
        start = int(m.group(1))
        end = min(int(m.group(2)) if m.group(2) else total - 1, total - 1)
        if start > end or start >= total:
            return _json_err("Range outside file", 416)
        length = end - start + 1

        def _iter_range():
            with file_path.open("rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(65536, rem))
                    if not chunk:
                        break
                    rem -= len(chunk)
                    yield chunk

        headers = {
            "Content-Range": f"bytes {start}-{end}/{total}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
            "Cache-Control": "no-store",
        }
        return StreamingResponse(_iter_range(), status_code=206, media_type=ctype, headers=headers)

    return FileResponse(file_path, media_type=ctype, headers={"Accept-Ranges": "bytes", "Cache-Control": "no-store"})


async def index_page(request: Request) -> Response:
    return FileResponse(WEB_DIR / "index.html")


async def research_page(request: Request) -> Response:
    return FileResponse(WEB_DIR / "research.html")


async def health(request: Request) -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "application": "bpdr_component1_aic",
        "boundary_checkpoint": str(boundary.DEFAULT_CHECKPOINT.name),
        "schema_handoff": "bpdr_studio_handoff/0.4",
    })


async def list_examples(request: Request) -> JSONResponse:
    descriptions = {
        "clean_hum.wav": "Clean sung/hummed phrase (expected: ACCEPT)",
        "hum_rain_0db.wav": "Hummed phrase with 0 dB rain noise (expected: ACCEPT / CLEAN)",
        "hum_ticks_10db.wav": "Hummed phrase with 10 dB background ticks",
        "hum_vacuum_0db.wav": "Hummed phrase with 0 dB fan/vacuum noise",
        "clipped.wav": "Intentionally clipped recording (expected: RERECORD_REQUIRED)",
        "speech.wav": "Spoken sentence (expected: RERECORD_REQUIRED + speech advisory)",
        "speech_noise.wav": "Noisy speech sample",
        "silence.wav": "Silent file (expected: TECHNICAL_FAILURE)",
    }
    items = []
    if EXAMPLES_DIR.is_dir():
        for p in sorted(EXAMPLES_DIR.glob("*.wav")):
            items.append({
                "name": p.name,
                "label": descriptions.get(p.name, p.stem.replace("_", " ").title()),
            })
    voc1 = WORKSPACE / "datasets" / "vocadito" / "Audio" / "vocadito_1.wav"
    if voc1.is_file():
        items.insert(0, {"name": "vocadito_1.wav", "label": "A real singer (Vocadito 1)"})
    return JSONResponse({"examples": items})


async def api_create_session(request: Request) -> JSONResponse:
    try:
        body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    except Exception:
        body = {}
    consent = bool(body.get("consent", True))
    if not consent:
        return _json_err("Privacy consent must be accepted before creating a session.", 400)
    data = sessions.create_session(consent=consent)
    return JSONResponse(data, status_code=201)


async def api_room_check(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    sdir = sessions.session_path(sid)
    ctype = request.headers.get("content-type", "")
    room_wav = sdir / "room_check_raw.wav"

    if "multipart/form-data" in ctype:
        too_big = _too_large(request, MAX_ROOM_BYTES)
        if too_big:
            return too_big
        form = await request.form()
        up = form.get("file")
        if up is None:
            return _json_err("Missing 'file' upload for room check", 400)
        room_bytes = await _read_limited(up, MAX_ROOM_BYTES)
        await up.close()
        if room_bytes is None:
            return _json_err("The room check recording is too large.", 413)
        room_wav.write_bytes(room_bytes)
        try:
            x, _ = E.load_mono(room_wav, max_s=6.0)
        except ValueError:
            # Extremely quiet silence is valid for room check; read directly without silence rejection
            data, sr_in = sf.read(room_wav, dtype="float32", always_2d=True)
            x = data.mean(axis=1)
    else:
        body = await request.json()
        preset = body.get("preset")
        if preset == "skip":
            sess["room_check"] = {"verdict": "skipped", "usable_reference": False, "tip": "Room check skipped."}
            sessions.save_session(sid, sess)
            return JSONResponse(sess["room_check"])
        rng = np.random.default_rng(7)
        n = int(2.5 * E.SR)
        if preset == "noisy":
            x = (0.03 * rng.standard_normal(n)).astype(np.float32)
        elif preset == "too_loud":
            x = (0.35 * rng.standard_normal(n)).astype(np.float32)
        else:
            x = (1e-4 * rng.standard_normal(n)).astype(np.float32)
        sf.write(room_wav, x, E.SR, subtype="PCM_16")

    res = room.room_check(x, sr=E.SR)
    if res.get("usable_reference"):
        sf.write(sdir / "room_noise.wav", x, E.SR, subtype="PCM_16")
        res["noise_profile_saved"] = True
    else:
        res["noise_profile_saved"] = False
    sess["room_check"] = res
    sessions.save_session(sid, sess)
    return JSONResponse(res)


async def api_upload_audio(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    sdir = sessions.session_path(sid)
    raw_path = sdir / "raw_input.wav"
    ctype = request.headers.get("content-type", "")

    if "multipart/form-data" in ctype:
        too_big = _too_large(request, MAX_UPLOAD_BYTES)
        if too_big:
            return too_big
        form = await request.form()
        up = form.get("file")
        if up is None:
            return _json_err("Missing audio file", 400)
        raw_bytes = await _read_limited(up, MAX_UPLOAD_BYTES)
        await up.close()
        if raw_bytes is None:
            return _json_err(f"That file is too large. The limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.", 413)
        raw_path.write_bytes(raw_bytes)
        source_label = getattr(up, "filename", "recording.wav") or "recording.wav"
    else:
        body = await request.json()
        ex_name = str(body.get("example_name", ""))
        cand = EXAMPLES_DIR / ex_name
        if not cand.is_file() and ex_name == "vocadito_1.wav":
            cand = WORKSPACE / "datasets" / "vocadito" / "Audio" / "vocadito_1.wav"
        if not cand.is_file():
            return _json_err(f"Unknown example audio: {ex_name}", 404)
        shutil.copy2(cand, raw_path)
        source_label = ex_name

    for old in ("chords", "context", "context_notes"):      # they describe the previous take in this session
        sess.pop(old, None)
    try:
        x_full, meta = E.load_mono(raw_path, max_s=None)
    except Exception as exc:
        message = str(exc) if isinstance(exc, ValueError) else UNREADABLE_AUDIO
        sess["upload_error"] = message
        sess["source_label"] = source_label
        sess["status"] = "TECHNICAL_FAILURE"
        sess["verdict"] = {
            "status": "TECHNICAL_FAILURE",
            "reasons": [message],
            "guidance": ["Check microphone or choose a valid non-silent WAV file."],
            "accepted_audio": None,
        }
        sessions.save_session(sid, sess)
        return JSONResponse({
            "source_label": source_label,
            "technical_failure": True,
            "error": message,
            "input_wav_url": f"/api/sessions/{sid}/files/raw_input.wav",
        })

    _, phrase_info = trim.select_best_phrase(x_full, sr=E.SR, max_duration_s=E.MAX_SECONDS)
    needs_trim = bool(phrase_info.get("phrase_selected") or phrase_info.get("trimmed_silence"))
    sess["source_label"] = source_label
    sess["upload_meta"] = meta
    sess["phrase_preview"] = phrase_info
    sess["upload_error"] = None
    sess["status"] = "AUDIO_READY"
    sessions.save_session(sid, sess)

    return JSONResponse({
        "source_label": source_label,
        "technical_failure": False,
        "duration_s": round(float(meta["source_duration_s"]), 2),
        "clipped_fraction": round(float(meta["clipped_fraction"]), 4),
        "clipped_spans_s": [[round(a, 2), round(b, 2)] for a, b in meta["clipped_spans_s"][:5]],
        "phrase_selection": phrase_info,
        "needs_trim_confirmation": needs_trim,
        "input_wav_url": f"/api/sessions/{sid}/files/raw_input.wav",
    })


VALID_STRATEGIES = ("none", "random", "lowest_confidence", "eig", "stopping_rule")
VALID_INTENTS = ("unsure", "sung", "hummed")
VALID_CHOICES = ("optA", "optB", "skip")


def _as_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"'{name}' must be a whole number between {lo} and {hi}.")
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a whole number between {lo} and {hi}.") from None
    if not lo <= number <= hi:
        raise ValueError(f"'{name}' must be between {lo} and {hi}.")
    return number


def _parse_analyze_params(body: Any) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    intent = str(body.get("intent", "unsure"))
    if intent not in VALID_INTENTS:
        raise ValueError(f"'intent' must be one of {', '.join(VALID_INTENTS)}.")
    strategy = str(body.get("strategy", "eig"))
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"'strategy' must be one of {', '.join(VALID_STRATEGIES)}.")
    time_range = body.get("time_range")
    if time_range is not None:
        if not (isinstance(time_range, (list, tuple)) and len(time_range) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in time_range)
                and 0 <= time_range[0] < time_range[1]):
            raise ValueError("'time_range' must be [start_s, end_s] with 0 <= start < end.")
        time_range = [float(time_range[0]), float(time_range[1])]
    return {
        "intent": intent,
        "strategy": strategy,
        "k": _as_int(body.get("k", qe.DEFAULT_K), "k", 0, qe.MAX_K),
        "auto_trim": bool(body.get("auto_trim", True)),
        "time_range": time_range,
        "capture": musical_context.parse_capture(body.get("capture")),
    }


def _actionable_candidates(cands: List[Dict[str, Any]], span_diag: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Keep a pitch question only if answering "centre" can actually change the audio.

    The research candidate generator also emits pitch questions for spans that are not repair candidates
    (high multi-view sensitivity only). `span_repair` skips those spans (shift 0), so offering "centre" would
    promise an edit that never happens. Product rule: ask only what the repair step can act on.
    Boundary questions are unaffected. (Research evaluation code is untouched.)
    """
    spans = {int(s["span_id"]): s for s in span_diag.get("spans", [])}
    kept = []
    for c in cands:
        if c.get("factor") != "pitch":
            kept.append(c)
            continue
        sp = spans.get(int(c.get("span_id", -1)))
        if sp and sp.get("review_repair_candidate") and abs(float(sp.get("recommended_shift_cents", 0.0))) >= 5.0:
            c = dict(c)
            c["recommended_shift_cents"] = round(
                float(np.clip(float(sp["recommended_shift_cents"]), -35.0, 35.0)), 1
            )
            kept.append(c)
    return kept


def _with_clip_urls(sid: str, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for q in questions:
        clips = q["clips"]
        clips["orig_url"] = f"/api/sessions/{sid}/files/prepared/{clips['orig_file']}"
        clips["opt_a_url"] = f"/api/sessions/{sid}/files/prepared/{clips['opt_a_file']}"
        clips["opt_b_url"] = f"/api/sessions/{sid}/files/prepared/{clips['opt_b_file']}"
    return questions


INTENT_STATE_LEGEND = {
    "confirmed_boundary": "The singer answered a split-or-held question for this span.",
    "confirmed_as_sung": "The singer chose to keep this span as sung.",
    "confirmed_centred": "The singer asked for this span to be nudged toward the note; see edit_outcome.",
    "accepted_overall": "The singer said the whole take sounds right; this span was not asked about individually.",
    "not_asked": "No question was asked about this span. This is NOT a confirmation.",
    "unresolved": "A question was possible but skipped or not asked.",
}

# The deployed question set is the research policy plus one product filter (see _actionable_candidates).
# The simulated evaluation behind /research used the unfiltered set and was not re-run with the filter.
PRODUCT_FILTER = "actionable_pitch_v1"

TRUST_NOTE = (
    "Hand-set heuristic from tracker confidence and the answers given. Not calibrated against listeners."
)


async def api_job(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sessions.session_path(sid)
    except ValueError as exc:
        return _json_err(str(exc), 400)
    return JSONResponse(sessions.get_job(sid))


async def api_analyze(request: Request) -> Response:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    raw_path = sessions.session_path(sid) / "raw_input.wav"
    if not raw_path.is_file():
        return _json_err("Upload or record audio before analyzing.", 400)

    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        params = _parse_analyze_params(body)
    except ValueError as exc:
        return _json_err(str(exc), 422)

    # CPU-bound work runs in a worker thread so the server keeps answering other requests.
    return await anyio.to_thread.run_sync(_analyze_job, sid, sess, params)


def _analyze_job(sid: str, sess: Dict[str, Any], params: Dict[str, Any]) -> Response:
    sdir = sessions.session_path(sid)
    raw_path = sdir / "raw_input.wav"
    intent, strategy, k = params["intent"], params["strategy"], params["k"]
    auto_trim, time_range = params["auto_trim"], params["time_range"]

    sessions.set_job(sid, state="queued", stage="Waiting for a free analysis slot", progress=0)
    if not sessions.wait_for_job_slot(timeout_s=180.0):
        sessions.set_job(sid, state="error", stage="The server is busy. Please try again.", progress=0)
        return _json_err("The server is busy right now. Please try again in a moment.", 503)

    job_id = uuid.uuid4().hex[:12]
    t_start = time.perf_counter()
    try:
        sessions.set_job(sid, state="running", stage="Checking recording quality and tracking pitch", progress=10)
        room_noise = None
        room_noise_path = sdir / "room_noise.wav"
        if room_noise_path.is_file():
            rn, _ = sf.read(room_noise_path, dtype="float32", always_2d=True)
            room_noise = rn.mean(axis=1)

        out_dir = sdir / "prepared"
        res = pipeline.prepare(
            raw_path,
            out_dir,
            intent=intent,
            with_pyin=True,
            room_noise=room_noise,
            auto_trim=auto_trim,
            time_range=time_range,
            with_boundary_hints=True,
        )

        sessions.set_job(sid, state="running", stage="Finding moments that might be unclear", progress=60)
        status = res["status"]
        verdict: Dict[str, Any] = {
            "status": status,
            "analysis_status": status,
            "reasons": res.get("reasons", []),
            "guidance": res.get("guidance", []),
            "advisories": res.get("advisories", []),
            "quality": res.get("quality"),
            "phrase_selection": res.get("phrase_selection"),
            "speech_detected": bool(res.get("speech_detected", False)),
            "accepted_audio": None,
            "accepted_sha256": None,
        }

        if status in ("ACCEPT_UNCHANGED", "ACCEPT_PREPARED"):
            prep_wav = Path(res["accepted_audio"])
            sidecar_data = _scrub_paths(json.loads(Path(res["sidecar"]).read_text(encoding="utf-8")))
            Path(res["sidecar"]).write_text(json.dumps(sidecar_data, indent=2), encoding="utf-8")
            x_prep, _ = sf.read(prep_wav, dtype="float32", always_2d=True)
            x_mono = x_prep.mean(axis=1)
            dur = float(res["duration_s"])

            t_s = np.asarray(sidecar_data["t_s"], dtype=float)
            f0_hz = np.asarray([np.nan if v is None else float(v) for v in sidecar_data["f0_hz"]], dtype=float)
            conf = np.asarray(sidecar_data["confidence"], dtype=float)
            voiced = np.asarray(sidecar_data["voiced"], dtype=bool)
            trk = {"t": t_s, "f0": f0_hz, "voiced": voiced, "conf": conf}

            b_hints = sidecar_data.get("boundary_hints")
            span_diag = res.get("span_diagnostics") or (
                b_hints.get("span_diagnostics") if b_hints else boundary.analyze_boundary_spans(trk, {"peaks_s": []}, end_s=dur)
            )

            cands = qe.extract_ambiguity_candidates(
                trk,
                x=x_mono,
                sr=E.SR,
                boundary_hints=b_hints,
                span_diagnostics=span_diag,
                duration_s=dur,
            )
            cands = _actionable_candidates(cands, span_diag)
            cands = qe.calibrate_candidate_probabilities(cands)
            selected_qs = qe.select_questions(cands, k=k, max_k=qe.MAX_K, strategy=strategy)
            sessions.set_job(sid, state="running", stage="Preparing short listening clips", progress=80)
            selected_qs = qe.render_question_audio_clips(selected_qs, x_mono, out_dir, sr=E.SR)
            _with_clip_urls(sid, selected_qs)

            intent_map, trust_curve = qe.compute_intent_and_trust(
                span_diagnostics=span_diag,
                candidates=cands,
                answers_by_qid={},
                duration_s=dur,
            )

            trust_curve.update({"calibrated": False, "basis": TRUST_NOTE})

            # Copy initial prepared.wav -> accepted.wav (updated if user confirms repairs in Screen 7)
            accepted_wav = out_dir / "accepted.wav"
            shutil.copy2(prep_wav, accepted_wav)

            tune = _heard_notes(res["notes"])
            offset_s = float((res.get("phrase_selection") or {}).get("start_s") or 0.0)
            context = musical_context.build(tune, params["capture"], offset_s)
            if context["tempo_bpm"]["value"] is None and context["first_beat_s"]["value"] is None:
                beat = beat_guess.guess_beat(tune)
                if beat:
                    for name in ("tempo_bpm", "first_beat_s"):
                        context[name] = {"value": beat[name], "source": "estimated", "confidence": beat["fit"]}
                    context["metre"] = {"value": 4, "source": "estimated", "confidence": None}
                    musical_context.refresh_bars(context, tune)
            context["tune_warning"] = verdict["tune_warning"] = beat_guess.tune_warning(tune, dur)
            if tune and len(context["key_candidates"]) == 2:
                chord_preview.render_key_question(tune, context["key_candidates"], out_dir)
            else:
                context["key_question"].update(needed=False, reason=None)
            if context["key_question"]["reason"] == "unsure":
                # Held-out test (rq2a_results.json): asking whenever unsure was not shown to help, even with perfect answers.
                # The question stays one tap away; it only opens by itself when the tune does not fit the captured home chord.
                context["key_question"]["needed"] = False
            sess["context"], sess["context_notes"] = context, tune
            sess.pop("chords", None)

            verdict.update({
                "duration_s": round(dur, 3),
                "accepted_audio": str(accepted_wav),
                "accepted_sha256": _sha256_file(accepted_wav),
                "waveform": _waveform_envelope(x_mono),
                "pitch_track": {
                    "t_s": sidecar_data["t_s"],
                    "f0_hz": sidecar_data["f0_hz"],
                    "voiced": sidecar_data["voiced"],
                    "confidence": sidecar_data["confidence"],
                },
                "boundary_hints": {
                    "peaks_s": b_hints.get("peaks_s", []) if b_hints else [],
                    "threshold": b_hints.get("threshold") if b_hints else None,
                    "model": b_hints.get("model") if b_hints else None,
                },
                "span_diagnostics": span_diag,
                "bpdr_multiview": res.get("bpdr_multiview") or sidecar_data.get("bpdr_multiview"),
                "audio_urls": {
                    "original": f"/api/sessions/{sid}/files/prepared/original_mono.wav",
                    "heard_before": f"/api/sessions/{sid}/files/prepared/heard_before.wav",
                    "heard_after": f"/api/sessions/{sid}/files/prepared/heard_after.wav",
                    "prepared": f"/api/sessions/{sid}/files/prepared/accepted.wav",
                },
            })
            sess["aic"] = {
                "strategy": strategy,
                "k": k,
                "policy_hash": qe.policy_hash(),
                "product_filter": PRODUCT_FILTER,
                "all_candidates": cands,
                "questions": selected_qs,
                "intent_map": intent_map,
                "trust_curve": trust_curve,
                "user_answers": {"strategy": strategy, "policy_hash": qe.policy_hash(),
                                 "product_filter": PRODUCT_FILTER, "answers": []},
                "centred_span_ids": [],
                "repairs": None,
            }

        elapsed_s = round(time.perf_counter() - t_start, 3)
        verdict["processing_elapsed_s"] = elapsed_s
        if status not in ("ACCEPT_UNCHANGED", "ACCEPT_PREPARED"):
            sess.pop("context", None)
            sess.pop("context_notes", None)
        sess["status"] = status
        sess["verdict"] = verdict
        sess["job"] = {"job_id": job_id, "state": "complete", "step": "done", "progress": 100, "elapsed_s": elapsed_s}
        sessions.save_session(sid, sess)
        sessions.set_job(sid, state="done", stage="Done", progress=100)
        return JSONResponse({"job_id": job_id, "status": status, "elapsed_s": elapsed_s, "verdict": _scrub_paths(verdict)})
    except Exception:
        traceback.print_exc()   # details stay in the server log, not in the browser
        sessions.set_job(sid, state="error", stage="Analysis failed", progress=0)
        return _json_err("Analysis failed on this recording. Please try another take.", 500)
    finally:
        sessions.release_job_lock()


def _heard_notes(notes: Dict[str, Any]) -> List[Dict[str, Any]]:
    found = notes.get("after_fasttnet_boundary_hints") or notes.get("after_prepared_pesto") or []
    return [{k: float(n[k]) for k in ("onset_s", "duration_s", "pitch_midi")} for n in found]


def _context_view(sid: str, context: Dict[str, Any]) -> Dict[str, Any]:
    base = f"/api/sessions/{sid}/files/prepared"
    ready = len(context["key_candidates"]) == 2
    return {**context, "missing_for_chords": musical_context.missing_for_chords(context),
            "key_clips": {"optA": f"{base}/key_optA.wav", "optB": f"{base}/key_optB.wav"} if ready else None}


def _load_context(request: Request) -> Any:
    """(sid, session) for an accepted take, or an error response."""
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)
    if "context" not in sess:
        return _json_err("There is no accepted recording in this session yet.", 400)
    return sid, sess


async def api_context(request: Request) -> JSONResponse:
    """Read the musical setting, or add one thing the singer told us: the home note, tapped beats or the genre."""
    got = _load_context(request)
    if isinstance(got, Response):
        return got
    sid, sess = got
    context = sess["context"]
    if request.method == "POST":
        try:
            body = await request.json()
            if not isinstance(body, dict) or len(body) != 1:
                raise ValueError("Send exactly one of 'key_choice', 'taps_s' or 'genre'.")
            if "key_choice" in body:
                musical_context.answer_key(context, body["key_choice"])
            elif "taps_s" in body:
                for name, value in musical_context.beats_from_taps(body["taps_s"]).items():
                    context[name] = {"value": value, "source": "user", "confidence": None}
                context["metre"] = {"value": 4, "source": "user", "confidence": None}
                musical_context.refresh_bars(context, sess["context_notes"])
            elif "genre" in body:
                context["genre"] = {"value": musical_context.parse_capture({"genre": body["genre"]})["genre"], "source": "user", "confidence": None}
            else:
                raise ValueError("Send exactly one of 'key_choice', 'taps_s' or 'genre'.")
        except (ValueError, KeyError, TypeError) as exc:
            return _json_err(str(exc) if type(exc) is ValueError else "That request could not be read.", 422)
        sess.pop("chords", None)              # chords made with the old setting no longer describe this take
        sessions.save_session(sid, sess)
    return JSONResponse(_context_view(sid, context))


async def api_chords(request: Request) -> Response:
    got = _load_context(request)
    if isinstance(got, Response):
        return got
    sid, sess = got
    missing = musical_context.missing_for_chords(sess["context"])
    if missing:
        return JSONResponse({"error": "We need the beat and the home note of your tune before chords can be made.", "missing": missing}, status_code=409)
    return await anyio.to_thread.run_sync(_chords_job, sid, sess)


def _chords_job(sid: str, sess: Dict[str, Any]) -> Response:
    if not sessions.wait_for_job_slot(timeout_s=180.0):
        return _json_err("The server is busy right now. Please try again in a moment.", 503)
    out_dir = sessions.session_path(sid) / "prepared"
    try:
        made = chord_preview.make_chords(out_dir / "accepted.wav", sess["context"], out_dir / "with_chords.wav")
    except Exception:
        traceback.print_exc()
        return _json_err("The chord stage could not run on this take. Your recording is still saved.", 503)
    finally:
        sessions.release_job_lock()
    sess["chords"] = {**made, "made_from_sha256": _sha256_file(out_dir / "accepted.wav"), "audio_url": f"/api/sessions/{sid}/files/prepared/with_chords.wav"}
    sessions.save_session(sid, sess)
    return JSONResponse(sess["chords"])


async def api_get_verdict(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)
    if "verdict" not in sess:
        return _json_err("Analysis has not been run yet", 400)
    return JSONResponse(_scrub_paths(sess["verdict"]))


def _regenerate_questions(sid: str, sess: Dict[str, Any], aic: Dict[str, Any], strategy: str, k: int) -> None:
    selected = qe.select_questions(aic["all_candidates"], k=k, max_k=qe.MAX_K, strategy=strategy)
    out_dir = sessions.session_path(sid) / "prepared"
    x_prep, _ = sf.read(out_dir / "prepared.wav", dtype="float32", always_2d=True)
    selected = qe.render_question_audio_clips(selected, x_prep.mean(axis=1), out_dir, sr=E.SR)
    _with_clip_urls(sid, selected)
    aic["strategy"] = strategy
    aic["k"] = k
    aic["questions"] = selected
    sessions.save_session(sid, sess)


async def api_get_questions(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    aic = sess.get("aic")
    if not aic:
        return _json_err("No clarification questions available for this session status", 400)

    strategy = request.query_params.get("strategy", aic.get("strategy", "eig"))
    if strategy not in VALID_STRATEGIES:
        return _json_err(f"'strategy' must be one of {', '.join(VALID_STRATEGIES)}.", 422)
    try:
        k = _as_int(request.query_params.get("k", aic.get("k", qe.DEFAULT_K)), "k", 0, qe.MAX_K)
    except ValueError as exc:
        return _json_err(str(exc), 422)
    if strategy != aic.get("strategy") or k != aic.get("k"):
        await anyio.to_thread.run_sync(_regenerate_questions, sid, sess, aic, strategy, k)

    return JSONResponse({
        "strategy": aic["strategy"],
        "k": aic["k"],
        "policy_hash": aic["policy_hash"],
        "questions": aic["questions"],
        "intent_map": aic["intent_map"],
        "trust_curve": aic["trust_curve"],
    })


async def api_submit_answers(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    aic = sess.get("aic")
    verdict = sess.get("verdict")
    if not aic or not verdict:
        return _json_err("Session is not ready for clarification answers", 400)

    try:
        body = await request.json()
    except Exception:
        return _json_err("Request body must be valid JSON.", 422)
    if not isinstance(body, dict):
        return _json_err("Request body must be a JSON object.", 422)
    confirmed_as_heard = body.get("confirmed_as_heard", False)
    answers = body.get("answers", [])
    if not isinstance(confirmed_as_heard, bool) or not isinstance(answers, list):
        return _json_err("'confirmed_as_heard' must be true/false and 'answers' must be a list.", 422)

    # Only answers to questions this server issued, with known choices, once each. Timestamps are server-side.
    issued = {q["qid"] for q in aic.get("questions", [])}
    seen: set = set()
    clean_answers: List[Dict[str, Any]] = []
    for a in answers:
        if not isinstance(a, dict) or a.get("qid") not in issued:
            return _json_err("An answer refers to a question that was not asked in this session.", 422)
        if a.get("choice") not in VALID_CHOICES:
            return _json_err(f"Each choice must be one of {', '.join(VALID_CHOICES)}.", 422)
        if a["qid"] in seen:
            return _json_err("Each question can be answered only once.", 422)
        seen.add(a["qid"])
        clean_answers.append({
            "qid": a["qid"],
            "choice": a["choice"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        })
    answers = clean_answers
    out_dir = sessions.session_path(sid) / "prepared"

    if confirmed_as_heard and not answers:
        confirmation.record_confirmation(out_dir, confirmed=True, notes_version="after_boundary_hints")
        # The singer said the whole take sounds right. Record that as an overall acceptance, not as a
        # per-span confirmation: spans never asked about stay distinguishable downstream.
        for row in aic["intent_map"]:
            if row["state"] in ("unresolved", "not_asked"):
                row["state"] = "accepted_overall"
        aic["user_answers"] = {
            "strategy": aic["strategy"],
            "policy_hash": aic["policy_hash"],
            "product_filter": PRODUCT_FILTER,
            "confirmed_as_heard": True,
            "answers": [],
        }
        aic["centred_span_ids"] = []
        sessions.save_session(sid, sess)
        return JSONResponse({
            "intent_map": aic["intent_map"],
            "trust_curve": aic["trust_curve"],
            "user_answers": aic["user_answers"],
            "centred_span_ids": [],
            "needs_repair_review": False,
        })

    applied = qe.apply_user_answers(
        candidates=aic["all_candidates"],
        span_diagnostics=verdict["span_diagnostics"],
        answers=answers,
        duration_s=float(verdict["duration_s"]),
        strategy=aic["strategy"],
    )
    applied["trust_curve"].update({"calibrated": False, "basis": TRUST_NOTE})
    aic["intent_map"] = applied["intent_map"]
    aic["trust_curve"] = applied["trust_curve"]
    aic["user_answers"] = applied["user_answers"]
    aic["user_answers"]["product_filter"] = PRODUCT_FILTER
    aic["centred_span_ids"] = applied["centred_span_ids"]
    aic["confirmed_boundaries"] = applied["confirmed_boundaries"]

    confirmation.record_confirmation(
        out_dir,
        confirmed=not applied["needs_repair_review"],
        notes_version="after_boundary_hints",
        user_comment="Clarified via Active Intent Confirmation",
    )
    sessions.save_session(sid, sess)

    return JSONResponse({
        "intent_map": aic["intent_map"],
        "trust_curve": aic["trust_curve"],
        "user_answers": aic["user_answers"],
        "centred_span_ids": aic["centred_span_ids"],
        "needs_repair_review": applied["needs_repair_review"],
    })


async def api_repair(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    aic = sess.get("aic")
    verdict = sess.get("verdict")
    if not aic or not verdict:
        return _json_err("Session is not ready for repair", 400)

    try:
        body = await request.json()
    except Exception:
        body = {}

    if not isinstance(body, dict):
        return _json_err("Request body must be a JSON object.", 422)
    approved_ids = body.get("approved_span_ids")
    if approved_ids is None:
        approved_ids = aic.get("centred_span_ids", [])
    if not isinstance(approved_ids, list):
        return _json_err("'approved_span_ids' must be a list of span numbers.", 422)
    known_spans = {int(s["span_id"]) for s in verdict["span_diagnostics"].get("spans", [])}
    try:
        approved_ids = [_as_int(i, "approved_span_ids", 0, 10_000) for i in approved_ids]
    except ValueError as exc:
        return _json_err(str(exc), 422)
    if any(i not in known_spans for i in approved_ids):
        return _json_err("'approved_span_ids' contains a span that does not exist in this recording.", 422)

    return await anyio.to_thread.run_sync(_repair_locked, sid, sess, approved_ids)


def _repair_locked(sid: str, sess: Dict[str, Any], approved_ids: List[int]) -> Response:
    if not sessions.wait_for_job_slot(timeout_s=180.0):
        return _json_err("The server is busy right now. Please try again in a moment.", 503)
    try:
        return _repair_inner(sid, sess, approved_ids)
    finally:
        sessions.release_job_lock()


def _repair_inner(sid: str, sess: Dict[str, Any], approved_ids: List[int]) -> Response:
    aic = sess["aic"]
    verdict = sess["verdict"]
    out_dir = sessions.session_path(sid) / "prepared"
    prep_wav = out_dir / "prepared.wav"
    accepted_wav = out_dir / "accepted.wav"
    x_prep, _ = sf.read(prep_wav, dtype="float32", always_2d=True)
    x_mono = x_prep.mean(axis=1)

    pt = verdict["pitch_track"]
    trk_before = {
        "t": np.asarray(pt["t_s"], dtype=float),
        "f0": np.asarray([np.nan if v is None else float(v) for v in pt["f0_hz"]], dtype=float),
        "voiced": np.asarray(pt["voiced"], dtype=bool),
        "conf": np.asarray(pt["confidence"], dtype=float),
    }

    rep = span_repair.verify_and_apply_span_repairs(
        x=x_mono,
        trk_before=trk_before,
        span_diagnostics=verdict["span_diagnostics"],
        approved_span_ids=approved_ids,
        sr=E.SR,
        max_shift_cents=35.0,
    )

    # The delivered status must always describe the delivered audio: edits applied -> ACCEPT_PREPARED,
    # none (all reverted, rolled back or never requested) -> the status from the original analysis.
    base_status = verdict.get("analysis_status", verdict["status"])
    if rep["applied_count"] > 0:
        sf.write(accepted_wav, rep["audio"], E.SR, subtype="PCM_24")
        new_status = "ACCEPT_PREPARED"
    else:
        shutil.copy2(prep_wav, accepted_wav)
        new_status = base_status
    sess["status"] = new_status
    verdict["status"] = new_status

    sha_val = _sha256_file(accepted_wav)
    verdict["accepted_audio"] = str(accepted_wav)
    verdict["accepted_sha256"] = sha_val

    # Save short per-span A/B clips for Screen 7 review
    edits_out = []
    for ed in rep.get("edits", []):
        sid_num = ed["span_id"]
        t0 = max(0.0, float(ed["start_s"]) - 0.30)
        t1 = min(len(x_mono) / E.SR, float(ed["end_s"]) + 0.30)
        i0, i1 = int(t0 * E.SR), int(t1 * E.SR)
        b_name = f"span_{sid_num}_before.wav"
        a_name = f"span_{sid_num}_after.wav"
        sf.write(out_dir / b_name, E.normalize(x_mono[i0:i1]), E.SR, subtype="PCM_16")
        sf.write(out_dir / a_name, E.normalize(rep["audio"][i0:i1]), E.SR, subtype="PCM_16")
        edits_out.append({
            **ed,
            "before_url": f"/api/sessions/{sid}/files/prepared/{b_name}",
            "after_url": f"/api/sessions/{sid}/files/prepared/{a_name}",
        })

    # Keep earlier rollbacks visible: a second call only re-sends what the singer kept.
    previous = aic.get("repairs") or {}
    carried =[e for e in previous.get("edits", []) if not e.get("verified")
               and int(e["span_id"]) not in {int(x["span_id"]) for x in edits_out}]
    edits_out = edits_out + carried
    repair_summary = {
        "repair_status": rep["status"],
        "applied_count": rep["applied_count"],
        "rolled_back_count": rep["rolled_back_count"],
        "edits": edits_out,
        "accepted_sha256": sha_val,
        "delivered_status": new_status,
    }
    # Record what actually happened to each span the singer asked to centre (traceability).
    applied_ids = {int(e["span_id"]) for e in rep.get("edits", []) if e.get("verified")}
    previous = aic.get("repairs") or {}
    rolled_before = {int(e["span_id"]) for e in previous.get("edits", []) if not e.get("verified")}
    rolled_now = {int(e["span_id"]) for e in rep.get("edits", []) if not e.get("verified")}
    for row in aic.get("intent_map", []):
        if row.get("state") == "confirmed_centred":
            span_id = int(row["span_id"])
            if span_id in applied_ids:
                row["edit_outcome"] = "applied"
            elif span_id in rolled_now or span_id in rolled_before:
                row["edit_outcome"] = "rolled_back_by_check"
            else:
                row["edit_outcome"] = "reverted_by_singer"
    aic["repairs"] = repair_summary
    sess.pop("chords", None)
    sessions.save_session(sid, sess)
    return JSONResponse(repair_summary)


async def api_handoff(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    verdict = sess.get("verdict")
    if not verdict:
        return _json_err("Analysis has not been run yet", 400)

    status = verdict["status"]
    if status in ("RERECORD_REQUIRED", "TECHNICAL_FAILURE"):
        return JSONResponse({
            "schema": "bpdr_studio_handoff/0.4",
            "session_id": sid,
            "status": status,
            "accepted_audio": None,
            "accepted_sha256": None,
            "reasons": verdict.get("reasons", []),
            "guidance": verdict.get("guidance", []),
            "sidecar": None,
            "intent_map": {"status_tag": "proposal", "spans": []},
            "trust_curve": {"status_tag": "proposal", "times_s": [], "trust": []},
            "user_answers": None,
            "processing_elapsed_s": verdict.get("processing_elapsed_s"),
        })

    out_dir = sessions.session_path(sid) / "prepared"
    accepted_wav = out_dir / "accepted.wav"
    sidecar_path = out_dir / "sidecar.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    aic = sess.get("aic", {})

    # Update sidecar with v0.2 AIC fields (marked proposal where teammate adoption is needed)
    sidecar["schema"] = "bpdr_studio_handoff/0.4"
    sidecar["intent_map"] = {
        "status_tag": "proposal",
        "adoption_note": "Vishwa adopts confirmed_boundary as a segmentation constraint.",
        "spans": aic.get("intent_map", []),
    }
    sidecar["trust_curve"] = aic.get("trust_curve", {"status_tag": "proposal", "times_s": [], "trust": []})
    sidecar["user_answers"] = aic.get("user_answers")
    sidecar["repairs"] = aic.get("repairs")
    context = sess.get("context")
    sidecar["musical_context"] = context
    sidecar["versions"] = {
        "as_sung": {"file": "prepared.wav", "sha256": _sha256_file(out_dir / "prepared.wav")},
        "repaired": {"file": "accepted.wav", "sha256": _sha256_file(accepted_wav)} if (aic.get("repairs") or {}).get("applied_count") else None,
    }
    sidecar = _scrub_paths(sidecar)
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    sha_val = _sha256_file(accepted_wav)
    return JSONResponse(_scrub_paths({
        "schema": "bpdr_studio_handoff/0.4",
        "session_id": sid,
        "status": status,
        "accepted_audio": str(accepted_wav),
        "accepted_audio_url": f"/api/sessions/{sid}/files/prepared/accepted.wav",
        "accepted_sha256": sha_val,
        "sidecar_url": f"/api/sessions/{sid}/files/prepared/sidecar.json",
        "processing_elapsed_s": verdict.get("processing_elapsed_s"),
        "intent_map": sidecar["intent_map"],
        "trust_curve": sidecar["trust_curve"],
        "user_answers": sidecar["user_answers"],
        "repairs": aic.get("repairs"),
        "musical_context": _context_view(sid, context) if context else None,
        "versions": sidecar["versions"],
        "chords": sess.get("chords"),
        "state_legend": INTENT_STATE_LEGEND,
        "question_policy": {
            "engine_policy_hash": qe.policy_hash(),
            "product_filter": PRODUCT_FILTER,
            "evaluated_with_product_filter": False,
            "note": "The simulated evaluation used the unfiltered question set and has not been re-run with the product filter.",
        },
        "downstream_contracts": [
            {"owner": "Vishwa (Melody Understanding)", "consumes": "accepted.wav + sidecar.json + confirmed_boundary", "status": "proposal (needs Vishwa adoption for sidecar/constraints)"},
            {"owner": "Pasan (Chord Planning)", "consumes": "notes + beat grid + musical_context (key, tempo, first beat) + optional trust_curve", "status": "proposal (needs Pasan adoption of musical_context and trust_curve)"},
            {"owner": "Rahul (Chord Refinement)", "consumes": "melody + planned chords", "status": "unchanged"},
        ],
        "sidecar": sidecar,
    }))


async def api_speech_preview(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        sess = sessions.load_session(sid)
    except FileNotFoundError:
        return _json_err("Session not found", 404)
    except ValueError as exc:
        return _json_err(str(exc), 400)

    sdir = sessions.session_path(sid)
    raw_path = sdir / "raw_input.wav"
    if not raw_path.is_file():
        return _json_err("Audio not uploaded", 400)

    def _render() -> Optional[Dict[str, Any]]:
        if not sessions.wait_for_job_slot(timeout_s=180.0):
            return None
        try:
            x, _ = E.load_mono(raw_path, max_s=E.MAX_SECONDS)
            trk = E.pesto_track(E.normalize(x))
            m = speech.speech_to_melody(x, trk, tonic_pc=0, scale="major", bpm=100)
            wav = synth.render_notes(m["notes"], len(x) / E.SR, sr=E.SR)
            sf.write(sdir / "speech_melody_preview.wav", wav, E.SR, subtype="PCM_16")
            return m
        finally:
            sessions.release_job_lock()

    m = await anyio.to_thread.run_sync(_render)
    if m is None:
        return _json_err("The server is busy right now. Please try again in a moment.", 503)
    return JSONResponse({
        "outside_research_claim": True,
        "note": "Creative speech-to-melody preview only (explicitly outside the Component 1 research claim).",
        "notes": m["notes"],
        "wav_url": f"/api/sessions/{sid}/files/speech_melody_preview.wav",
    })


async def api_delete_session(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    try:
        removed = sessions.delete_session(sid)
    except ValueError as exc:
        return _json_err(str(exc), 400)
    return JSONResponse({"deleted": removed > 0, "removed_folders": removed, "session_id": sid})


async def api_session_file(request: Request) -> Response:
    sid = request.path_params["session_id"]
    rel = request.path_params["filepath"]
    try:
        sdir = sessions.session_path(sid).resolve()
    except ValueError as exc:
        return _json_err(str(exc), 400)
    target = (sdir / rel).resolve()
    if not target.is_relative_to(sdir) or not SERVABLE_FILE.fullmatch(rel.replace("\\", "/")):
        return _json_err("Forbidden path", 403)
    return _file_range_response(request, target)


async def api_research_summary(request: Request) -> JSONResponse:
    files = {
        "aic_dev": RESULTS_DIR / "studio" / "aic" / "aic_dev_results.json",
        "aic_declaration": RESULTS_DIR / "studio" / "aic" / "declaration.json",
        "vocadito_benchmark": RESULTS_DIR / "studio" / "r1" / "studio_vocadito_benchmark.json",
        "vocadito_benchmark_noisy": RESULTS_DIR / "studio" / "r1" / "studio_vocadito_benchmark_noisy.json",
        "frame_control": RESULTS_DIR / "studio" / "evidence" / "frame_control.json",
        "r2_control": RESULTS_DIR / "transformer_usability" / "2026-11-17_r2_weight_matched_control" / "results.json",
        "v5_ladder": RESULTS_DIR / "studio" / "r1" / "v5" / "ladder_results.json",
        "r4_benchmark": RESULTS_DIR / "studio" / "r4" / "r4_delivered_wav_benchmark.json",
        "nfr_audit": RESULTS_DIR / "studio" / "nfr" / "nfr_and_gate_audit.json",
        "w0_benchmarks": RESULTS_DIR / "studio" / "w0" / "w0_open_benchmarks.json",
        "w3_heldout": RESULTS_DIR / "studio" / "w3" / "w3_public_heldout_results.json",
    }

    provenance = []
    loaded: Dict[str, Any] = {}
    for key, p in files.items():
        if p.is_file():
            loaded[key] = json.loads(p.read_text(encoding="utf-8"))
            provenance.append({
                "key": key,
                "path": str(p.relative_to(WORKSPACE)).replace("\\", "/"),
                "sha256": _sha256_file(p),
            })

    # Extract concise R2 summary directly from saved results.json
    r2_summary = None
    if "r2_control" in loaded:
        r2 = loaded["r2_control"]
        r2_summary = {
            "fit_health": r2.get("fit_health"),
            "advance_to_delivery": r2.get("advance_to_delivery"),
            "production_eligible": r2.get("production_eligible"),
            "declaration_sha256": r2.get("declaration_sha256"),
            "arms": {},
        }
        for arm_name, arm_data in r2.get("arms", {}).items():
            split_raw = arm_data.get("split", {}).get("raw", {}).get("groups", [])
            pos_vals = [g["positive_mae_cents"] for g in split_raw if g.get("positive_mae_cents") is not None]
            orig_vals = [g["original_mae_cents"] for g in split_raw if g.get("original_mae_cents") is not None]
            r2_summary["arms"][arm_name] = {
                "raw_positive_mae_cents": round(float(np.mean(pos_vals)), 3) if pos_vals else None,
                "raw_original_false_corr_cents": round(float(np.mean(orig_vals)), 3) if orig_vals else None,
            }

    voc_summary = loaded.get("vocadito_benchmark", {}).get("summary", {})

    return JSONResponse({
        "bpdr_4view_benchmark": {
            "retracted": True,
            "issue": "I-18",
            "reason": "Target leakage (ref_anchor_cents) and asymmetric gate_open_pen; quarantined in archive/retracted_benchmarks/.",
        },
        "aic_dev": loaded.get("aic_dev"),
        "vocadito_benchmark_summary": voc_summary,
        "r2_control_summary": r2_summary,
        "r4_benchmark": loaded.get("r4_benchmark"),
        "nfr_audit": loaded.get("nfr_audit"),
        "w0_benchmarks": loaded.get("w0_benchmarks"),
        "w3_heldout": loaded.get("w3_heldout"),
        "claims_ledger": CLAIMS_LEDGER,
        "provenance": provenance,
    })


routes = [
    Route("/", index_page),
    Route("/research", research_page),
    Route("/api/health", health),
    Route("/api/examples", list_examples),
    Route("/api/sessions", api_create_session, methods=["POST"]),
    Route("/api/sessions/{session_id}/room", api_room_check, methods=["POST"]),
    Route("/api/sessions/{session_id}/audio", api_upload_audio, methods=["POST"]),
    Route("/api/sessions/{session_id}/analyze", api_analyze, methods=["POST"]),
    Route("/api/sessions/{session_id}/job", api_job),
    Route("/api/sessions/{session_id}/verdict", api_get_verdict),
    Route("/api/sessions/{session_id}/questions", api_get_questions),
    Route("/api/sessions/{session_id}/answers", api_submit_answers, methods=["POST"]),
    Route("/api/sessions/{session_id}/repair", api_repair, methods=["POST"]),
    Route("/api/sessions/{session_id}/handoff", api_handoff),
    Route("/api/sessions/{session_id}/context", api_context, methods=["GET", "POST"]),
    Route("/api/sessions/{session_id}/chords", api_chords, methods=["POST"]),
    Route("/api/sessions/{session_id}/speech-preview", api_speech_preview, methods=["POST"]),
    Route("/api/sessions/{session_id}", api_delete_session, methods=["DELETE"]),
    Route("/api/sessions/{session_id}/files/{filepath:path}", api_session_file),
    Route("/api/research/summary", api_research_summary),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
]

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"
    ),
}


class SecurityHeadersMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {k.lower() for k, _ in headers}
                for name, value in SECURITY_HEADERS.items():
                    if name.lower().encode() not in present:
                        headers.append((name.lower().encode(), value.encode()))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


PURGE_INTERVAL_S = 15 * 60


async def _purge_loop() -> None:
    """Delete expired recordings on a timer, so an idle server still honours the 24 h rule."""
    while True:
        try:
            await anyio.to_thread.run_sync(
                retention.purge_expired, sessions.SESSIONS_DIR, retention.RETENTION_HOURS
            )
        except Exception:
            pass
        await asyncio.sleep(PURGE_INTERVAL_S)


@contextlib.asynccontextmanager
async def lifespan(_app: Starlette):
    task = asyncio.create_task(_purge_loop())
    try:
        yield
    finally:
        task.cancel()


app = Starlette(routes=routes, lifespan=lifespan)
app.add_middleware(SecurityHeadersMiddleware)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Component 1 Web Service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8505)
    args = parser.parse_args()
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    retention.purge_expired(sessions.SESSIONS_DIR, max_age_hours=retention.RETENTION_HOURS)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
