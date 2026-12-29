"""Production Adaptive Vocal Gateway + BPDR-STS v3 pipeline (Universal Pre-Conditioning + Modes 1, 2, 3 + Reject)."""

import json
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from .contracts import VocalMode, sha256_file
from .decomposition import (
    analyze_phrase_structure,
    extract_disentangled_prosody,
    extract_f0_independent,
    plan_heuristic_musical_targets,
)
from .drift_repair import unwarp_global_pitch_drift
from .gate import classify_vocal_input
from .genre_profiles import get_genre_profile
from .hivd import decode_harmony_implicative
from .metrics import evaluate_musicalization
from .note_repair import repair_singing
from .models import build_model, predictions_to_target_spans, spans_to_feature_tensors
from .preprocess import classify_vocal_tessitura, preprocess_universal_vocal
from .vocoder import musicalize_waveform

BPDR_STS_ROOT = Path(__file__).resolve().parents[2]
V2_1_CHECKPOINT = BPDR_STS_ROOT / "results" / "phase2c" / "bpdr_best_v2_1.pt"
V2_1_RESULTS_JSON = BPDR_STS_ROOT / "results" / "phase2c" / "phase2c_multiseed_results.json"
V2_CHECKPOINT = BPDR_STS_ROOT / "results" / "phase2b" / "bpdr_v2.pt"
DEFAULT_CHECKPOINT = BPDR_STS_ROOT / "results" / "phase2b" / "bpdr_no_ortho.pt"


def resolve_default_checkpoint() -> Path:
    """Prefer BPDR-STS v2.1 multi-seed winner, then v2, then v1 bpdr_no_ortho.pt."""
    if V2_1_CHECKPOINT.is_file():
        return V2_1_CHECKPOINT
    if V2_CHECKPOINT.is_file():
        return V2_CHECKPOINT
    return DEFAULT_CHECKPOINT


def _infer_v2_1_winning_arch() -> Optional[str]:
    if not V2_1_RESULTS_JSON.is_file():
        return None
    try:
        data = json.loads(V2_1_RESULTS_JSON.read_text(encoding="utf-8"))
        for key in ("winning_arch", "best_bpdr_arch", "winner_arch"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    except Exception:
        return None
    return None


def _load_model_for_checkpoint(
    ckpt: Path,
    arch: Optional[str] = None,
) -> Optional[Tuple[torch.nn.Module, str]]:
    """Load a BPDR-STS checkpoint, auto-detecting architecture when not specified."""
    if not ckpt.is_file():
        return None
    try:
        raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=True)
    except Exception:
        raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)

    ckpt_arch: Optional[str] = None
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        state_dict = raw_ckpt["state_dict"]
        if isinstance(raw_ckpt.get("arch"), str):
            ckpt_arch = raw_ckpt["arch"].strip().lower()
    else:
        state_dict = raw_ckpt

    candidates = []
    for a in (arch, ckpt_arch):
        if a and a not in candidates:
            candidates.append(a)
    if ckpt.resolve() == V2_1_CHECKPOINT.resolve():
        win = _infer_v2_1_winning_arch()
        if win and win not in candidates:
            candidates.append(win)
    for fallback_arch in ("bpdr_cnn_bigru", "bpdr_bigru", "entangled"):
        if fallback_arch not in candidates:
            candidates.append(fallback_arch)

    for cand in candidates:
        try:
            model = build_model(cand)
            model.load_state_dict(state_dict)
            model.eval()
            return model, cand
        except (RuntimeError, ValueError, KeyError):
            continue
    return None


def process_vocal_file(
    input_wav: Path,
    out_dir: Path,
    checkpoint_path: Optional[Path] = None,
    max_s: float = 20.0,
    scale: Optional[str] = None,
    genre: str = "pop",
    arch: Optional[str] = None,
    enable_preprocess: bool = True,
    clarity_enhance: bool = False,
    harmonic_focus: str = "balanced",
    use_hivd: bool = True,
    intent: str = "auto",
    key_hint: Optional[Tuple[int, str]] = None,
    repair_strength: float = 1.0,
) -> Dict[str, Any]:
    """Process one vocal recording through Universal Pre-Conditioning + Adaptive Vocal Gateway + BPDR-STS v3.

    ``intent="singing"`` is for people trying to sing, however badly: their own tune and timing are kept and off-key
    notes are moved to the likely intended ones. ``"speaking"`` always makes a new melody. ``"auto"`` uses the gate.
    """
    if intent not in ("auto", "singing", "speaking"):
        raise ValueError(f"Unknown intent: {intent}")
    t0 = time.perf_counter()
    input_wav = Path(input_wav)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = get_genre_profile(genre)
    effective_scale = scale if scale is not None else profile.scale

    x, sr = sf.read(input_wav, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = np.asarray(x, dtype=np.float32)
    if max_s is not None and len(x) > int(round(max_s * sr)):
        x = x[: int(round(max_s * sr))]

    if enable_preprocess:
        x_proc, preprocess_rep = preprocess_universal_vocal(x, int(sr))
        any_cleanup = bool(
            preprocess_rep.get("applied_hdemucs", False)
            or preprocess_rep.get("applied_denoise", False)
            or preprocess_rep.get("applied_level_norm", False)
        )
        x_work = x_proc if any_cleanup else x
    else:
        preprocess_rep = {
            "applied_hdemucs": False,
            "applied_denoise": False,
            "applied_level_norm": False,
            "skipped": True,
        }
        any_cleanup = False
        x_work = x

    times_s, f0_hz, voiced, tracker = extract_f0_independent(x_work, sr)
    gate = classify_vocal_input(x_work, sr, times_s, f0_hz, voiced)

    result: Dict[str, Any] = {
        "schema": "bpdr_sts_handoff/0.3",
        "source_path": str(input_wav),
        "source_sha256": sha256_file(input_wav),
        "sample_rate": int(sr),
        "duration_s": round(len(x_work) / max(sr, 1), 4),
        "genre": profile.name,
        "genre_profile": profile.to_dict(),
        "tracker": tracker,
        "preprocess_report": preprocess_rep,
        "tessitura": None,
        "gate": gate.to_dict(),
        "harmonizability_score_before": gate.harmonizability_score,
        "harmonizability_score_after": gate.harmonizability_score,
        "status": None,
        "accepted_audio": None,
        "accepted_sha256": None,
        "metrics": None,
        "latency_s": None,
    }

    if gate.mode == VocalMode.REJECT:
        result["status"] = "RERECORD_REQUIRED"
        result["latency_s"] = round(time.perf_counter() - t0, 4)
        return result

    accepted_path = out_dir / "accepted.wav"

    result["intent"] = intent
    if intent == "singing":
        fixed_x, rep = repair_singing(x_work, int(sr), times_s, f0_hz, voiced, strength=repair_strength, key_hint=key_hint)
        sf.write(accepted_path, fixed_x, sr, subtype="PCM_24")
        t_a, f0_a, v_a, _ = extract_f0_independent(fixed_x, int(sr))
        gate_after = classify_vocal_input(fixed_x, int(sr), t_a, f0_a, v_a)
        result["status"] = "ACCEPT_NOTES_REPAIRED" if rep["applied"] else "ACCEPT_UNCHANGED"
        result["planner"] = "note_repair" if rep["applied"] else "note_repair_passthrough"
        result["accepted_audio"] = str(accepted_path)
        result["accepted_sha256"] = sha256_file(accepted_path)
        result["note_repair"] = rep
        result["gate_after"] = gate_after.to_dict()
        result["harmonizability_score_after"] = gate_after.harmonizability_score
        result["latency_s"] = round(time.perf_counter() - t0, 4)
        return result

    # Mode 1: Clean Singing -> Strict Do-No-Harm Passthrough (0.0 sample diff when no cleanup applied)
    if gate.mode == VocalMode.CLEAN_SINGING and intent != "speaking":
        sf.write(accepted_path, x_work, sr, subtype="PCM_24")
        reloaded, _ = sf.read(accepted_path, dtype="float32")
        if reloaded.ndim > 1:
            reloaded = np.mean(reloaded, axis=1)
        ref_x = x if not any_cleanup else x_work
        max_diff = float(np.max(np.abs(ref_x - reloaded))) if len(ref_x) == len(reloaded) else -1.0
        result["status"] = "ACCEPT_UNCHANGED"
        result["accepted_audio"] = str(accepted_path)
        result["accepted_sha256"] = sha256_file(accepted_path)
        result["passthrough_max_abs_diff"] = round(max_diff, 8)
        result["latency_s"] = round(time.perf_counter() - t0, 4)
        return result

    # Mode 2: Amateur Drifting Singing -> Continuous Global Pitch-Drift Un-Warping
    if gate.mode == VocalMode.AMATEUR_DRIFTING_SINGING and intent != "speaking":
        repaired_x, drift_rep = unwarp_global_pitch_drift(x_work, int(sr), times_s, f0_hz, voiced)
        sf.write(accepted_path, repaired_x, sr, subtype="PCM_24")

        t_a, f0_a, v_a, _ = extract_f0_independent(repaired_x, int(sr))
        gate_after = classify_vocal_input(repaired_x, int(sr), t_a, f0_a, v_a)

        was_repaired = bool(drift_rep.get("applied", False))
        result["status"] = "ACCEPT_DRIFT_CORRECTED" if was_repaired else "ACCEPT_UNCHANGED"
        result["planner"] = "mode2_drift_unwarp" if was_repaired else "mode2_rollback_passthrough"
        result["accepted_audio"] = str(accepted_path)
        result["accepted_sha256"] = sha256_file(accepted_path)
        result["drift_repair"] = drift_rep
        result["gate_after"] = gate_after.to_dict()
        result["harmonizability_score_after"] = gate_after.harmonizability_score
        result["latency_s"] = round(time.perf_counter() - t0, 4)
        return result

    # Mode 3: Speech / Speak-Singing -> Tessitura-Adaptive Genre-Aware BPDR-STS v3 Musicalization
    prosody = extract_disentangled_prosody(x_work, sr, times_s, f0_hz, voiced)
    spans = prosody["spans"]
    if len(spans) < 2 or prosody["speaker_median_hz"] <= 0:
        sf.write(accepted_path, x_work, sr, subtype="PCM_24")
        result["status"] = "ACCEPT_UNCHANGED"
        result["accepted_audio"] = str(accepted_path)
        result["accepted_sha256"] = sha256_file(accepted_path)
        result["note"] = "Too few voiced syllables for musicalization; passed through unchanged."
        result["latency_s"] = round(time.perf_counter() - t0, 4)
        return result

    tess = classify_vocal_tessitura(float(prosody["speaker_median_hz"]))
    result["tessitura"] = tess
    effective_register_lift_st = float(profile.register_lift_st) * float(tess["lift_scale"])
    max_up_st = float(tess["max_up_st"])

    ckpt = Path(checkpoint_path) if checkpoint_path is not None else resolve_default_checkpoint()
    targets = None
    planner_used = "heuristic_fallback"
    loaded = _load_model_for_checkpoint(ckpt, arch=arch)
    hivd_diag: Optional[Dict[str, Any]] = None
    if loaded is not None:
        model, loaded_arch = loaded
        xb, xp = spans_to_feature_tensors(spans, total_duration_s=len(x_work) / sr)
        with torch.no_grad():
            pd, pp, deg_logits, _ = model.forward_with_logits(
                torch.from_numpy(xb).unsqueeze(0),
                torch.from_numpy(xp).unsqueeze(0),
            )
            pred_log_dur = pd[0].numpy()
            pred_rel_semi = pp[0].numpy()
            logits_np = deg_logits[0].numpy()

        if use_hivd:
            p_info = analyze_phrase_structure(spans)
            sp_rel = np.array([s.rel_semitones for s in spans], dtype=float)
            durs = [s.duration_s for s in spans]
            est_warped_durs = [
                float(s.duration_s) * float(np.clip(np.exp(float(pred_log_dur[idx])), 0.75, profile.max_dur_scale))
                for idx, s in enumerate(spans)
            ]
            pred_rel_semi, hivd_diag = decode_harmony_implicative(
                logits_np,
                pred_rel_semi,
                sp_rel,
                durs,
                p_info["prominence"],
                p_info["is_phrase_end"],
                genre=profile.name,
                harmonic_focus=harmonic_focus,
                onsets_s=[s.onset_s for s in spans],
                bpm=profile.bpm,
                warped_durations_s=est_warped_durs,
            )

        targets = predictions_to_target_spans(
            spans,
            prosody["speaker_median_hz"],
            pred_log_dur,
            pred_rel_semi,
            scale=effective_scale,
            ablation_mode="full",
            register_lift_st=effective_register_lift_st,
            max_dur_scale=profile.max_dur_scale,
            preserve_decoded_degrees=bool(use_hivd),
        )
        planner_used = f"{loaded_arch}:{ckpt.name}" + ("+hivd" if use_hivd else "")

    if targets is None:
        targets = plan_heuristic_musical_targets(spans, prosody["speaker_median_hz"], scale=effective_scale)
        planner_used = "heuristic_fallback"

    synth_x, synth_rep = musicalize_waveform(
        x_work,
        sr,
        targets,
        times_s,
        f0_hz,
        voiced,
        backend="parselmouth",
        apply_duration_warp=True,
        genre=profile.name,
        max_up_st=max_up_st,
        clarity_enhance=clarity_enhance,
    )
    sf.write(accepted_path, synth_x, sr, subtype="PCM_24")
    metrics = evaluate_musicalization(x_work, synth_x, sr, targets)

    t_a, f0_a, v_a, _ = extract_f0_independent(synth_x, int(sr))
    gate_after = classify_vocal_input(synth_x, int(sr), t_a, f0_a, v_a)

    result["status"] = "ACCEPT_MUSICALIZED"
    result["planner"] = planner_used
    result["accepted_audio"] = str(accepted_path)
    result["accepted_sha256"] = sha256_file(accepted_path)
    result["synthesis_report"] = synth_rep.to_dict()
    result["hivd_diagnostics"] = hivd_diag
    result["metrics"] = metrics
    result["gate_after"] = gate_after.to_dict()
    result["harmonizability_score_after"] = gate_after.harmonizability_score
    result["latency_s"] = round(time.perf_counter() - t0, 4)
    return result
