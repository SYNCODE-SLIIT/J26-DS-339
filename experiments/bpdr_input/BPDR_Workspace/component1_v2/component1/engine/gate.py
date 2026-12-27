"""Vocal quality and musicality gate for routing input audio."""

from typing import List
import numpy as np
from scipy.stats import theilslopes

from .contracts import GateDecision, VocalMode


def compute_plateau_fraction(
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    tol_cents: float = 40.0,
    min_plateau_s: float = 0.15,
) -> float:
    """Return fraction of voiced frames belonging to steady pitch plateaus."""
    t = np.asarray(times_s, dtype=float)
    f0 = np.asarray(f0_hz, dtype=float)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (f0 > 0)
    if v.sum() < 5 or len(t) < 3:
        return 0.0

    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return 0.0

    cents = np.where(v, 1200.0 * np.log2(np.where(v, f0, 440.0) / 440.0), np.nan)
    held = 0
    i = 0
    n = len(cents)
    while i < n:
        if np.isfinite(cents[i]):
            j = i + 1
            while j < n and np.isfinite(cents[j]):
                med = float(np.median(cents[i : j + 1]))
                if abs(cents[j] - med) >= tol_cents:
                    break
                j += 1
            if (j - i) * dt >= min_plateau_s:
                held += j - i
            i = max(j, i + 1)
        else:
            i += 1
    return float(held / max(int(v.sum()), 1))


def estimate_global_pitch_drift(
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    window_s: float = 2.0,
    step_s: float = 0.25,
) -> float:
    """Estimate total global pitch-center drift in cents across the voiced span.

    Uses sliding 2.0 s windows of unwrapped semitone pitch-class residuals anchored
    to the singer's initial tonal center, then fits a robust Theil-Sen linear slope.
    """
    t = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(t) & np.isfinite(f0) & (f0 > 0.0)
    if int(np.sum(v)) < 5:
        return 0.0

    t_v = t[v]
    f0_v = f0[v]
    order = np.argsort(t_v)
    t_v = t_v[order]
    f0_v = f0_v[order]

    t_start = float(t_v[0])
    t_end = float(t_v[-1])
    voiced_span = t_end - t_start
    if voiced_span < 0.4:
        return 0.0

    cents_v = 1200.0 * np.log2(f0_v / 440.0)

    eff_window = float(window_s) if voiced_span >= float(window_s) * 1.25 else max(0.5, 0.5 * voiced_span)
    eff_step = min(float(step_s), max(0.05, 0.25 * eff_window))

    starts = np.arange(t_start, max(t_start, t_end - eff_window) + 1e-9, eff_step)
    if len(starts) == 0 or (t_end - eff_window) - starts[-1] > 0.25 * eff_step:
        starts = np.append(starts, max(t_start, t_end - eff_window))

    w_times: List[float] = []
    w_angles: List[float] = []
    for ws in starts:
        we = ws + eff_window
        mask = (t_v >= ws) & (t_v <= we)
        if int(np.sum(mask)) < 5:
            continue
        theta = 2.0 * np.pi * (cents_v[mask] / 100.0)
        mean_sin = float(np.mean(np.sin(theta)))
        mean_cos = float(np.mean(np.cos(theta)))
        if float(np.hypot(mean_cos, mean_sin)) < 0.10:
            continue
        w_times.append(float(np.mean(t_v[mask])))
        w_angles.append(float(np.arctan2(mean_sin, mean_cos)))

    if len(w_times) < 2:
        return 0.0

    w_t = np.asarray(w_times, dtype=np.float64)
    unwrapped_rad = np.unwrap(np.asarray(w_angles, dtype=np.float64))
    w_cents = unwrapped_rad * (100.0 / (2.0 * np.pi))
    residuals = w_cents - w_cents[0]

    if len(w_t) == 2:
        dt_w = float(w_t[1] - w_t[0])
        if dt_w <= 1e-6:
            return 0.0
        slope = float((residuals[1] - residuals[0]) / dt_w)
    else:
        res = theilslopes(residuals, w_t)
        slope = float(res.slope)

    if not np.isfinite(slope):
        return 0.0
    return float(slope * voiced_span)


def estimate_polyphony_bleed(
    audio: np.ndarray,
    sr: int,
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    fmin_hz: float = 100.0,
    fmax_hz: float = 4000.0,
    max_harmonics: int = 8,
    harmonic_tol_cents: float = 45.0,
) -> float:
    """Estimate fraction of voiced STFT energy (100-4000 Hz) outside harmonics 1..8 (+/- 45 c).

    Returns a value in [0.0, 1.0]; higher values indicate backing-track bleed or polyphony.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    t = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(t) & np.isfinite(f0) & (f0 > 0.0)
    if len(x) < 64 or sr <= 0 or int(np.sum(v)) < 3:
        return 0.0

    win_len = max(64, int(round(0.080 * sr)))
    if win_len % 2 == 1:
        win_len += 1
    n_fft = 1
    while n_fft < max(win_len, 2048):
        n_fft <<= 1

    window = np.hanning(win_len)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    hi_hz = min(float(fmax_hz), 0.5 * float(sr))
    band = (freqs >= float(fmin_hz)) & (freqs <= hi_hz)
    if not np.any(band):
        return 0.0
    band_freqs = freqs[band]

    # Minimum half-bandwidth covers the Hann main lobe so pure solo sinusoids do not leak
    min_half_bw_hz = 1.25 * (float(sr) / float(win_len))
    cents_ratio = (2.0 ** (float(harmonic_tol_cents) / 1200.0)) - 1.0

    v_idx = np.flatnonzero(v)
    if len(v_idx) > 200:
        pick = np.linspace(0, len(v_idx) - 1, 200, dtype=int)
        v_idx = v_idx[pick]

    half_win = win_len // 2
    n_samples = len(x)
    harmonics = np.arange(1, max_harmonics + 1, dtype=np.float64)
    frame_bleeds: List[float] = []

    for idx in v_idx:
        center = int(round(t[idx] * sr))
        start = center - half_win
        end = start + win_len
        if start >= 0 and end <= n_samples:
            seg = x[start:end]
        else:
            seg = np.zeros(win_len, dtype=np.float64)
            src_lo = max(0, start)
            src_hi = min(n_samples, end)
            if src_hi > src_lo:
                dst_lo = src_lo - start
                seg[dst_lo : dst_lo + (src_hi - src_lo)] = x[src_lo:src_hi]

        power = np.abs(np.fft.rfft(seg * window, n=n_fft)) ** 2
        band_power = power[band]
        total_e = float(np.sum(band_power))
        if total_e <= 1e-12:
            continue

        f0_i = float(f0[idx])
        h_freqs = harmonics * f0_i
        h_freqs = h_freqs[(h_freqs >= float(fmin_hz) - min_half_bw_hz) & (h_freqs <= hi_hz + min_half_bw_hz)]
        if len(h_freqs) == 0:
            continue

        harm_mask = np.zeros(len(band_freqs), dtype=bool)
        for fk in h_freqs:
            half_bw = max(fk * cents_ratio, min_half_bw_hz)
            harm_mask |= np.abs(band_freqs - fk) <= half_bw

        harm_e = float(np.sum(band_power[harm_mask]))
        bleed = float(np.clip(1.0 - (harm_e / total_e), 0.0, 1.0))
        frame_bleeds.append(bleed)

    if not frame_bleeds:
        return 0.0
    return float(np.clip(np.median(frame_bleeds), 0.0, 1.0))


def compute_harmonizability_score(
    plateau_fraction: float,
    global_drift_cents: float,
    voiced_ratio: float,
    clipped_fraction: float,
    polyphony_bleed_risk: float,
) -> float:
    """Compute a 0-100 vocal harmonizability readiness score."""
    pf = float(plateau_fraction) if np.isfinite(plateau_fraction) else 0.0
    dc = abs(float(global_drift_cents)) if np.isfinite(global_drift_cents) else 200.0
    vr = float(voiced_ratio) if np.isfinite(voiced_ratio) else 0.0
    cf = float(clipped_fraction) if np.isfinite(clipped_fraction) else 1.0
    pb = float(polyphony_bleed_risk) if np.isfinite(polyphony_bleed_risk) else 1.0

    plateau_sub = float(np.clip(pf / 0.55, 0.0, 1.0))
    drift_sub = float(np.clip(1.0 - dc / 200.0, 0.0, 1.0))
    voiced_sub = float(np.clip(vr / 0.45, 0.0, 1.0))
    clip_sub = float(np.clip(1.0 - cf / 0.02, 0.0, 1.0))
    bleed_sub = float(np.clip(1.0 - pb / 0.70, 0.0, 1.0))

    voiced_gate = float(np.clip(vr / 0.10, 0.0, 1.0))
    clip_gate = float(np.clip(1.0 - cf / 0.05, 0.0, 1.0))

    raw = (
        0.35 * plateau_sub
        + 0.25 * drift_sub
        + 0.15 * voiced_sub
        + 0.10 * clip_sub
        + 0.15 * bleed_sub
    )
    score = 100.0 * raw * voiced_gate * clip_gate
    return float(np.clip(score, 0.0, 100.0))


def classify_vocal_input(
    audio: np.ndarray,
    sr: int,
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    clip_threshold: float = 0.02,
    min_voiced_ratio: float = 0.10,
    min_rms_db: float = -55.0,
    # Empirically calibrated on 40 Vocadito tracks (29 singers) vs speech examples (phase1/gate_calibration_report.json)
    speech_plateau_threshold: float = 0.209,
    drift_threshold_cents: float = 65.0,
    polyphony_bleed_threshold: float = 0.35,
) -> GateDecision:
    """Classify vocal input into REJECT, CLEAN_SINGING, AMATEUR_DRIFTING_SINGING, or SPEECH_OR_SPEAK_SINGING."""
    x = np.asarray(audio, dtype=np.float32)
    duration_s = float(len(x) / max(sr, 1))
    if len(x) == 0 or duration_s < 0.25:
        reason = "Recording is empty or shorter than 0.25 s."
        return GateDecision(
            mode=VocalMode.REJECT,
            reason=reason,
            plateau_fraction=0.0,
            voiced_ratio=0.0,
            clipped_fraction=0.0,
            rms_db=-120.0,
            duration_s=duration_s,
            harmonizability_score=0.0,
            global_drift_cents=0.0,
            polyphony_bleed_risk=0.0,
            polyphony_warning=False,
            advisories=(reason,),
        )

    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-9)))
    clipped_fraction = float(np.mean(np.abs(x) >= 0.99))

    if rms_db < min_rms_db:
        reason = f"Recording is near-silent ({rms_db:.1f} dBFS < {min_rms_db:.1f} dBFS)."
        return GateDecision(
            mode=VocalMode.REJECT,
            reason=reason,
            plateau_fraction=0.0,
            voiced_ratio=0.0,
            clipped_fraction=clipped_fraction,
            rms_db=rms_db,
            duration_s=duration_s,
            harmonizability_score=0.0,
            global_drift_cents=0.0,
            polyphony_bleed_risk=0.0,
            polyphony_warning=False,
            advisories=(reason,),
        )

    if clipped_fraction > clip_threshold:
        reason = f"Clipped sample fraction {100.0 * clipped_fraction:.1f}% exceeds {100.0 * clip_threshold:.1f}%."
        return GateDecision(
            mode=VocalMode.REJECT,
            reason=reason,
            plateau_fraction=0.0,
            voiced_ratio=0.0,
            clipped_fraction=clipped_fraction,
            rms_db=rms_db,
            duration_s=duration_s,
            harmonizability_score=0.0,
            global_drift_cents=0.0,
            polyphony_bleed_risk=0.0,
            polyphony_warning=False,
            advisories=(reason,),
        )

    v = np.asarray(voiced, dtype=bool) & np.isfinite(f0_hz) & (np.asarray(f0_hz) > 0)
    voiced_ratio = float(np.mean(v)) if len(v) > 0 else 0.0
    if voiced_ratio < min_voiced_ratio:
        reason = f"Voiced ratio {100.0 * voiced_ratio:.1f}% is below {100.0 * min_voiced_ratio:.1f}%."
        return GateDecision(
            mode=VocalMode.REJECT,
            reason=reason,
            plateau_fraction=0.0,
            voiced_ratio=voiced_ratio,
            clipped_fraction=clipped_fraction,
            rms_db=rms_db,
            duration_s=duration_s,
            harmonizability_score=0.0,
            global_drift_cents=0.0,
            polyphony_bleed_risk=0.0,
            polyphony_warning=False,
            advisories=(reason,),
        )

    plateau = compute_plateau_fraction(times_s, f0_hz, v)
    global_drift_cents = estimate_global_pitch_drift(times_s, f0_hz, v)
    polyphony_bleed_risk = estimate_polyphony_bleed(x, sr, times_s, f0_hz, v)
    polyphony_warning = bool(polyphony_bleed_risk >= polyphony_bleed_threshold)
    harmonizability_score = compute_harmonizability_score(
        plateau_fraction=plateau,
        global_drift_cents=global_drift_cents,
        voiced_ratio=voiced_ratio,
        clipped_fraction=clipped_fraction,
        polyphony_bleed_risk=polyphony_bleed_risk,
    )

    advisories: List[str] = []
    if polyphony_warning:
        advisories.append(
            f"Polyphony or backing-track bleed detected (bleed_risk={polyphony_bleed_risk:.2f} >= {polyphony_bleed_threshold:.2f}); dry solo vocals recommended."
        )

    if plateau < speech_plateau_threshold:
        return GateDecision(
            mode=VocalMode.SPEECH_OR_SPEAK_SINGING,
            reason=f"Gliding/non-plateau pitch contour detected (plateau_fraction={plateau:.3f} < {speech_plateau_threshold:.2f}); route to BPDR-STS.",
            plateau_fraction=plateau,
            voiced_ratio=voiced_ratio,
            clipped_fraction=clipped_fraction,
            rms_db=rms_db,
            duration_s=duration_s,
            harmonizability_score=harmonizability_score,
            global_drift_cents=global_drift_cents,
            polyphony_bleed_risk=polyphony_bleed_risk,
            polyphony_warning=polyphony_warning,
            advisories=tuple(advisories),
        )

    if abs(global_drift_cents) >= drift_threshold_cents:
        advisories.append(
            f"Global tonal center drift of {global_drift_cents:+.1f} cents detected; gentle pitch-drift un-warping recommended."
        )
        return GateDecision(
            mode=VocalMode.AMATEUR_DRIFTING_SINGING,
            reason=(
                f"Steady pitch plateaus with global pitch drift detected "
                f"(plateau_fraction={plateau:.3f} >= {speech_plateau_threshold:.2f}, "
                f"|drift|={abs(global_drift_cents):.1f}c >= {drift_threshold_cents:.1f}c); "
                f"route to gentle drift un-warping."
            ),
            plateau_fraction=plateau,
            voiced_ratio=voiced_ratio,
            clipped_fraction=clipped_fraction,
            rms_db=rms_db,
            duration_s=duration_s,
            harmonizability_score=harmonizability_score,
            global_drift_cents=global_drift_cents,
            polyphony_bleed_risk=polyphony_bleed_risk,
            polyphony_warning=polyphony_warning,
            advisories=tuple(advisories),
        )

    return GateDecision(
        mode=VocalMode.CLEAN_SINGING,
        reason=(
            f"Steady pitch plateaus with stable tonal center detected "
            f"(plateau_fraction={plateau:.3f} >= {speech_plateau_threshold:.2f}, "
            f"|drift|={abs(global_drift_cents):.1f}c < {drift_threshold_cents:.1f}c); "
            f"pass through unchanged."
        ),
        plateau_fraction=plateau,
        voiced_ratio=voiced_ratio,
        clipped_fraction=clipped_fraction,
        rms_db=rms_db,
        duration_s=duration_s,
        harmonizability_score=harmonizability_score,
        global_drift_cents=global_drift_cents,
        polyphony_bleed_risk=polyphony_bleed_risk,
        polyphony_warning=polyphony_warning,
        advisories=tuple(advisories),
    )
