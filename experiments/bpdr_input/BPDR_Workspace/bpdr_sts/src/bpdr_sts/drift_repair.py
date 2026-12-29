"""Mode 2 global pitch-drift un-warping via Parselmouth TD-PSOLA with automatic rollback."""

from typing import Any, Dict, Tuple
import numpy as np

from .decomposition import extract_f0_independent
from .gate import estimate_global_pitch_drift


def unwarp_global_pitch_drift(
    audio: np.ndarray,
    sr: int,
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    max_correction_cents: float = 250.0,
    fmin: float = 65.0,
    fmax: float = 880.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Remove smooth linear global pitch drift while preserving local vibrato, scoops, and intervals.

    Fits a linear drift curve d(t) anchored at d(t_start) = 0, subtracts d(t) from the
    Praat TD-PSOLA PitchTier, re-measures drift independently, and rolls back to the
    original waveform if |drift_after| >= |drift_before| * 0.85.
    """
    orig_f32 = np.asarray(audio, dtype=np.float32).reshape(-1)
    t = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(t) & np.isfinite(f0) & (f0 > 0.0)

    drift_before = float(estimate_global_pitch_drift(t, f0, v))

    if len(orig_f32) == 0 or sr <= 0 or int(np.sum(v)) < 5:
        return orig_f32.copy(), {
            "applied": False,
            "rolled_back": False,
            "drift_before_cents": round(drift_before, 3),
            "drift_after_cents": round(drift_before, 3),
            "correction_applied_cents": 0.0,
            "slope_cents_per_s": 0.0,
            "voiced_span_s": 0.0,
            "max_correction_cents": float(max_correction_cents),
            "tracker": "none",
            "reason": "Insufficient voiced frames or empty audio; returned unchanged.",
        }

    t_v = t[v]
    t_start = float(np.min(t_v))
    t_end = float(np.max(t_v))
    voiced_span = float(t_end - t_start)

    if voiced_span < 0.4 or abs(drift_before) < 1e-3:
        return orig_f32.copy(), {
            "applied": False,
            "rolled_back": False,
            "drift_before_cents": round(drift_before, 3),
            "drift_after_cents": round(drift_before, 3),
            "correction_applied_cents": 0.0,
            "slope_cents_per_s": 0.0,
            "voiced_span_s": round(voiced_span, 4),
            "max_correction_cents": float(max_correction_cents),
            "tracker": "none",
            "reason": "Negligible drift or voiced span too short; returned unchanged.",
        }

    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError:
        return orig_f32.copy(), {
            "applied": False,
            "rolled_back": True,
            "drift_before_cents": round(drift_before, 3),
            "drift_after_cents": round(drift_before, 3),
            "correction_applied_cents": 0.0,
            "slope_cents_per_s": 0.0,
            "voiced_span_s": round(voiced_span, 4),
            "max_correction_cents": float(max_correction_cents),
            "tracker": "none",
            "reason": "praat-parselmouth is not installed; rolled back to original audio.",
        }

    cap = abs(float(max_correction_cents))
    correction_cents = float(np.clip(drift_before, -cap, cap))
    slope_cents_per_s = correction_cents / voiced_span

    x64 = orig_f32.astype(np.float64)
    in_dur = float(len(x64) / float(sr))
    snd = parselmouth.Sound(x64, sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", 0.01, float(fmin), float(fmax))
    orig_pt = call(manip, "Extract pitch tier")
    n_pts = int(call(orig_pt, "Get number of points"))

    new_pt = call("Create PitchTier", "drift_unwarp_pitch", 0.0, in_dur)
    if n_pts >= 2:
        for idx in range(1, n_pts + 1):
            t_pt = float(call(orig_pt, "Get time from index", idx))
            f_pt = float(call(orig_pt, "Get value at index", idx))
            if not np.isfinite(f_pt) or f_pt <= 0.0:
                continue
            dt_anchor = float(np.clip(t_pt - t_start, 0.0, voiced_span))
            d_t = slope_cents_per_s * dt_anchor
            f_new = float(np.clip(f_pt * (2.0 ** (-d_t / 1200.0)), fmin, fmax))
            call(new_pt, "Add point", t_pt, f_new)
    else:
        for t_pt, f_pt in zip(t[v], f0[v]):
            dt_anchor = float(np.clip(float(t_pt) - t_start, 0.0, voiced_span))
            d_t = slope_cents_per_s * dt_anchor
            f_new = float(np.clip(float(f_pt) * (2.0 ** (-d_t / 1200.0)), fmin, fmax))
            call(new_pt, "Add point", float(t_pt), f_new)

    call([manip, new_pt], "Replace pitch tier")
    res_snd = call(manip, "Get resynthesis (overlap-add)")
    y = np.asarray(res_snd.values[0], dtype=np.float32)

    # Prevent clipping if overlap-add slightly exceeds full scale
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.98:
        y = (y * (0.98 / peak)).astype(np.float32)

    t_after, f0_after, v_after, tracker = extract_f0_independent(y, sr, fmin=fmin, fmax=fmax)
    drift_after = float(estimate_global_pitch_drift(t_after, f0_after, v_after))

    if (not np.isfinite(drift_after)) or (abs(drift_after) >= abs(drift_before) * 0.85):
        return orig_f32.copy(), {
            "applied": False,
            "rolled_back": True,
            "drift_before_cents": round(drift_before, 3),
            "drift_after_cents": round(drift_before, 3),
            "candidate_drift_after_cents": round(drift_after, 3) if np.isfinite(drift_after) else None,
            "correction_applied_cents": 0.0,
            "slope_cents_per_s": round(slope_cents_per_s, 3),
            "voiced_span_s": round(voiced_span, 4),
            "max_correction_cents": float(max_correction_cents),
            "tracker": tracker,
            "reason": (
                f"Rollback triggered: |drift_after| ({abs(drift_after):.1f}c) >= "
                f"0.85 * |drift_before| ({0.85 * abs(drift_before):.1f}c)."
            ),
        }

    return y, {
        "applied": True,
        "rolled_back": False,
        "drift_before_cents": round(drift_before, 3),
        "drift_after_cents": round(drift_after, 3),
        "correction_applied_cents": round(correction_cents, 3),
        "slope_cents_per_s": round(slope_cents_per_s, 3),
        "voiced_span_s": round(voiced_span, 4),
        "max_correction_cents": float(max_correction_cents),
        "tracker": tracker,
        "reason": (
            f"Un-warped global pitch drift from {drift_before:+.1f}c to {drift_after:+.1f}c "
            f"(anchored at t={t_start:.2f}s)."
        ),
    }
