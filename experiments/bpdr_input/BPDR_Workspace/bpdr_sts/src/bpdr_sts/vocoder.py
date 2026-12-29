"""Timbre-preserving vocal re-synthesis backends (Parselmouth TD-PSOLA and optional WORLD)."""

import importlib.util
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.signal import butter, lfilter, sosfilt, sosfiltfilt

from .contracts import MusicalTargetSpan, SynthesisReport
from .genre_profiles import get_genre_profile


MIN_VOWEL_DURATION_SCALE = 0.55
MAX_VOWEL_DURATION_SCALE = 2.0


def available_backends() -> Dict[str, bool]:
    """Report which vocal re-synthesis backends are installed."""
    return {
        "parselmouth": importlib.util.find_spec("parselmouth") is not None,
        "world": importlib.util.find_spec("pyworld") is not None,
    }


def _highpass_filter(audio: np.ndarray, sr: int, cutoff_hz: float = 85.0) -> np.ndarray:
    """Gentle zero-phase high-pass filter to remove speech rumble and sub-fundamental fry."""
    x = np.asarray(audio, dtype=np.float64)
    nyq = 0.5 * float(sr)
    if len(x) < 32 or cutoff_hz <= 0.0 or cutoff_hz >= 0.45 * nyq:
        return x
    sos = butter(2, cutoff_hz / nyq, btype="highpass", output="sos")
    return sosfiltfilt(sos, x)


def _clean_f0_contour(
    times_s: np.ndarray,
    orig_f0_hz: np.ndarray,
    voiced: np.ndarray,
    fmin: float = 65.0,
    fmax: float = 880.0,
    max_interp_gap_s: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove octave errors and creaky vocal-fry F0 glitches before PitchTier construction."""
    t = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(orig_f0_hz, dtype=np.float64).copy()
    v = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (f0 >= fmin) & (f0 <= fmax)
    if int(np.sum(v)) < 3:
        return f0, v

    valid_idx = np.flatnonzero(v)
    med_f0 = float(np.median(f0[valid_idx]))
    if not np.isfinite(med_f0) or med_f0 <= 0:
        return f0, v

    # 1. Octave-fold obvious octave-halving (vocal fry) and octave-doubling spikes
    semi = 12.0 * np.log2(f0[valid_idx] / med_f0)
    for k, idx in enumerate(valid_idx):
        s_val = semi[k]
        if s_val < -9.5 and f0[idx] * 2.0 <= fmax:
            cand = f0[idx] * 2.0
            if abs(12.0 * np.log2(cand / med_f0)) < abs(s_val):
                f0[idx] = cand
        elif s_val > 9.5 and f0[idx] * 0.5 >= fmin:
            cand = f0[idx] * 0.5
            if abs(12.0 * np.log2(cand / med_f0)) < abs(s_val):
                f0[idx] = cand

    # 2. Local 5-point median outlier rejection for creaky glottal-pulse jumps
    n_v = len(valid_idx)
    semi_v = 12.0 * np.log2(f0[valid_idx] / med_f0)
    local_med = np.empty_like(semi_v)
    for k in range(n_v):
        lo = max(0, k - 2)
        hi = min(n_v, k + 3)
        local_med[k] = float(np.median(semi_v[lo:hi]))

    reliable_mask = np.abs(semi_v - local_med) <= 4.5
    reliable_idx = valid_idx[reliable_mask]
    if len(reliable_idx) >= 2:
        log_rel = np.log2(f0[reliable_idx])
        # Replace unreliable frames and short creaky dropouts via log-F0 linear interpolation
        for k in range(len(reliable_idx) - 1):
            i0 = int(reliable_idx[k])
            i1 = int(reliable_idx[k + 1])
            if i1 - i0 > 1 and (t[i1] - t[i0]) <= max_interp_gap_s:
                t_seg = t[i0 + 1 : i1]
                interp_log = np.interp(t_seg, [t[i0], t[i1]], [log_rel[k], log_rel[k + 1]])
                f0[i0 + 1 : i1] = np.clip(2.0 ** interp_log, fmin, fmax)
                v[i0 + 1 : i1] = True
        # Drop isolated unreliable outliers outside interpolatable gaps
        unrel_idx = valid_idx[~reliable_mask]
        for idx in unrel_idx:
            if not (idx > reliable_idx[0] and idx < reliable_idx[-1] and v[idx]):
                # Snap to local median instead of leaving a creaky spike
                pos = int(np.searchsorted(valid_idx, idx))
                f0[idx] = float(np.clip(med_f0 * (2.0 ** (local_med[min(pos, n_v - 1)] / 12.0)), fmin, fmax))

    # 3. Light 3-point median smooth over contiguous voiced frames to suppress single-frame jitter
    v_idx = np.flatnonzero(v)
    if len(v_idx) >= 3:
        smoothed = f0[v_idx].copy()
        for k in range(1, len(v_idx) - 1):
            if v_idx[k] - v_idx[k - 1] == 1 and v_idx[k + 1] - v_idx[k] == 1:
                smoothed[k] = float(np.median(f0[v_idx[k - 1 : k + 2]]))
        f0[v_idx] = smoothed

    return f0, v


def _span_warped_time(
    sub_t: np.ndarray,
    sp: MusicalTargetSpan,
    use_duration_scale: bool = True,
) -> Tuple[np.ndarray, float]:
    """Map input timestamps within a span to output (warped) elapsed time from span onset."""
    scale = (
        float(np.clip(sp.duration_scale, MIN_VOWEL_DURATION_SCALE, MAX_VOWEL_DURATION_SCALE))
        if use_duration_scale
        else 1.0
    )
    v0 = float(np.clip(sp.vowel_core_start_s, sp.onset_s, sp.offset_s))
    v1 = float(np.clip(sp.vowel_core_end_s, v0, sp.offset_s))

    pre = np.maximum(0.0, np.minimum(sub_t, v0) - sp.onset_s)
    core = np.maximum(0.0, np.minimum(sub_t, v1) - v0) * scale
    post = np.maximum(0.0, sub_t - v1)
    t_out_rel = pre + core + post
    dur_out = max(0.04, (v0 - sp.onset_s) + scale * (v1 - v0) + (sp.offset_s - v1))
    return t_out_rel, dur_out


def _clamp_upward_target_f0(
    target_f0_hz: float,
    source_f0_hz: float,
    soft_up_st: float = 4.5,
    hard_up_st: float = 6.0,
    max_up_st: Optional[float] = None,
) -> float:
    """Soft-tanh compress upward pitch shifts above soft_up_st (default +4.5 st, hard cap +6.0 st) for natural timbre."""
    tgt = max(float(target_f0_hz), 40.0)
    src = float(source_f0_hz)
    if not np.isfinite(src) or src <= 0.0:
        return tgt
    src_safe = max(src, 40.0)
    eff_hard = float(max_up_st) if max_up_st is not None else float(hard_up_st)
    eff_soft = float(soft_up_st)
    if max_up_st is not None and eff_soft >= eff_hard:
        eff_soft = max(0.0, eff_hard - 1.5)
    shift_st = 12.0 * float(np.log2(tgt / src_safe))
    if eff_hard <= 0.0:
        clamped_st = min(shift_st, eff_hard)
        return float(src_safe * (2.0 ** (clamped_st / 12.0)))
    if shift_st <= eff_soft:
        return tgt
    headroom = max(0.1, eff_hard - eff_soft)
    clamped_st = eff_soft + headroom * float(np.tanh((shift_st - eff_soft) / headroom))
    return float(src_safe * (2.0 ** (clamped_st / 12.0)))


def _build_target_f0_curve(
    times_s: np.ndarray,
    orig_f0_hz: np.ndarray,
    voiced: np.ndarray,
    target_spans: Sequence[MusicalTargetSpan],
    vibrato_cents: float = 15.0,
    vibrato_hz: float = 5.3,
    vibrato_delay_s: float = 0.16,
    vibrato_min_dur_s: float = 0.28,
    scoop_cents: float = -28.0,
    scoop_dur_s: float = 0.040,
    legato_glide_s: float = 0.040,
    legato_max_gap_s: float = 0.090,
    wide_leap_st: float = 5.0,
    wide_leap_glide_s: float = 0.055,
    soft_up_shift_st: float = 4.5,
    hard_up_shift_st: float = 6.0,
    max_up_st: Optional[float] = None,
    micro_prosody_blend: float = 0.22,
    micro_prosody_max_cents: float = 30.0,
    use_duration_scale: bool = True,
) -> np.ndarray:
    """Construct expressive, organic singing F0 curve with comfort-zone clamping, micro-prosody, and FM vibrato."""
    t = np.asarray(times_s, dtype=np.float64)
    clean_f0, clean_v = _clean_f0_contour(t, orig_f0_hz, voiced)
    out_f0 = clean_f0.copy()
    v = clean_v

    sorted_spans = sorted(target_spans, key=lambda s: s.onset_s)
    prev_target_cents: Optional[float] = None

    for i, sp in enumerate(sorted_spans):
        prev_sp = sorted_spans[i - 1] if i > 0 else None
        gap_s = float(sp.onset_s - prev_sp.offset_s) if prev_sp is not None else float("inf")
        is_legato = prev_sp is not None and gap_s <= legato_max_gap_s

        eff_target_hz = _clamp_upward_target_f0(
            sp.target_f0_hz,
            sp.source_f0_hz,
            soft_up_st=soft_up_shift_st,
            hard_up_st=hard_up_shift_st,
            max_up_st=max_up_st,
        )
        target_cents = 1200.0 * np.log2(max(eff_target_hz, 40.0) / 440.0)
        ref_prev_cents = prev_target_cents if prev_target_cents is not None else target_cents
        leap_st = abs(target_cents - ref_prev_cents) / 100.0

        # Smooth any voiced frames strictly inside a short legato gap between syllables
        if is_legato and gap_s > 0.0:
            gap_m = v & (t > prev_sp.offset_s) & (t < sp.onset_s)
            if gap_m.any():
                u_gap = np.clip((t[gap_m] - prev_sp.offset_s) / max(gap_s, 1e-4), 0.0, 1.0)
                w_gap = 0.5 * (1.0 - np.cos(np.pi * u_gap))
                gap_cents = (1.0 - w_gap) * ref_prev_cents + w_gap * target_cents
                out_f0[gap_m] = 440.0 * (2.0 ** (gap_cents / 1200.0))

        m = v & (t >= sp.onset_s) & (t <= sp.offset_s)
        prev_target_cents = target_cents
        if not m.any():
            continue

        sub_t = t[m]
        t_out_rel, dur_out = _span_warped_time(sub_t, sp, use_duration_scale=use_duration_scale)
        v0 = float(np.clip(sp.vowel_core_start_s, sp.onset_s, sp.offset_s))
        v1 = float(np.clip(sp.vowel_core_end_s, v0, sp.offset_s))

        # Attack shaping: legato pitch glide (extended to 55 ms on leaps >= 5 st), or smooth onset scoop
        if is_legato:
            eff_glide_s = max(legato_glide_s, wide_leap_glide_s) if leap_st >= wide_leap_st else legato_glide_s
            glide_dur = min(eff_glide_s, 0.35 * dur_out)
            u = np.clip(t_out_rel / max(glide_dur, 1e-4), 0.0, 1.0)
            w = 0.5 * (1.0 - np.cos(np.pi * u))
            base_cents = (1.0 - w) * ref_prev_cents + w * target_cents
        else:
            sc_dur = min(scoop_dur_s, 0.30 * dur_out)
            u = np.clip(t_out_rel / max(sc_dur, 1e-4), 0.0, 1.0)
            scoop = scoop_cents * (0.5 * (1.0 + np.cos(np.pi * u)))
            base_cents = target_cents + scoop

        # Organic delayed frequency-modulated vibrato on sustained notes (>= 0.28 s output duration)
        if dur_out >= vibrato_min_dur_s and vibrato_cents > 0.0:
            vib_in_u = np.clip((t_out_rel - vibrato_delay_s) / 0.12, 0.0, 1.0)
            vib_in = 0.5 * (1.0 - np.cos(np.pi * vib_in_u))
            vib_out = np.clip((dur_out - t_out_rel) / 0.035, 0.0, 1.0)
            vib_env = vib_in * vib_out
            t_vib = np.maximum(0.0, t_out_rel - vibrato_delay_s)
            dt_vib = np.diff(t_vib, prepend=t_vib[0])
            inst_vib_hz = vibrato_hz + 0.35 * np.sin(2.0 * np.pi * 0.7 * t_vib)
            vib_phase = np.cumsum(2.0 * np.pi * inst_vib_hz * dt_vib)
            vib_offset_c = vibrato_cents * vib_env * np.sin(vib_phase)
        else:
            vib_offset_c = np.zeros_like(t_out_rel)

        # Smooth vowel-core envelope: 1.0 inside [v0, v1], raised-cosine transition to 0.0 across consonant edges
        u_in = (
            np.clip((sub_t - sp.onset_s) / (v0 - sp.onset_s), 0.0, 1.0)
            if (v0 > sp.onset_s + 1e-4)
            else np.ones_like(sub_t)
        )
        u_out = (
            np.clip((sp.offset_s - sub_t) / (sp.offset_s - v1), 0.0, 1.0)
            if (sp.offset_s > v1 + 1e-4)
            else np.ones_like(sub_t)
        )
        core_env = np.minimum(
            0.5 * (1.0 - np.cos(np.pi * u_in)),
            0.5 * (1.0 - np.cos(np.pi * u_out)),
        )

        # Blend 22% of speaker's smoothed natural intra-syllable micro-prosody (+/-30 c) onto vowel-core plateau
        orig_seg = np.where(np.isfinite(clean_f0[m]) & (clean_f0[m] > 0), clean_f0[m], eff_target_hz)
        orig_cents = 1200.0 * np.log2(np.maximum(orig_seg, 40.0) / 440.0)
        core_mask = (sub_t >= v0) & (sub_t <= v1)
        med_core_cents = float(np.median(orig_cents[core_mask])) if core_mask.any() else float(np.median(orig_cents))
        raw_micro_c = orig_cents - med_core_cents
        if len(raw_micro_c) >= 3:
            k_win = min(5, len(raw_micro_c))
            if k_win % 2 == 0:
                k_win -= 1
            pad = k_win // 2
            padded = np.pad(raw_micro_c, (pad, pad), mode="edge")
            smoothed_micro_c = np.convolve(padded, np.ones(k_win, dtype=np.float64) / float(k_win), mode="valid")
        else:
            smoothed_micro_c = raw_micro_c
        micro_prosody_c = np.clip(smoothed_micro_c, -abs(micro_prosody_max_cents), abs(micro_prosody_max_cents))

        plateau_cents = base_cents + vib_offset_c + (micro_prosody_blend * core_env * micro_prosody_c)
        expressive_f0 = 440.0 * (2.0 ** (plateau_cents / 1200.0))

        # Keep consonant frames outside [v0, v1] much closer to natural pitch (gentle transition blend only)
        weight = 0.25 + 0.73 * core_env

        # Blend in log-frequency (musical pitch) space
        out_f0[m] = np.exp((1.0 - weight) * np.log(orig_seg) + weight * np.log(expressive_f0))

    return out_f0


def _vocal_room_reverb(audio: np.ndarray, sr: int, wet: float = 0.11) -> np.ndarray:
    """Short multi-tap early-reflection + Schroeder comb/allpass studio vocal ambience."""
    x = np.asarray(audio, dtype=np.float64)
    n = len(x)
    if n < 64 or wet <= 0.0:
        return x

    # 1. Warm early reflections (13-43 ms)
    er = np.zeros(n, dtype=np.float64)
    for delay_ms, gain in ((13.0, 0.34), (21.5, 0.25), (31.0, 0.18), (43.5, 0.12)):
        d = int(round(delay_ms * 1e-3 * sr))
        if 0 < d < n:
            er[d:] += gain * x[:-d]

    # 2. Short parallel Schroeder feedback comb filters (intimate studio room, RT60 ~0.35 s)
    comb_sum = np.zeros(n, dtype=np.float64)
    comb_specs = ((29.7, 0.46), (37.1, 0.43), (41.9, 0.40), (53.3, 0.37))
    for delay_ms, g in comb_specs:
        d = max(1, int(round(delay_ms * 1e-3 * sr)))
        if d < n:
            a = np.zeros(d + 1, dtype=np.float64)
            a[0] = 1.0
            a[d] = -g
            comb_sum += lfilter([1.0], a, x)
    rev = 0.45 * er + 0.18 * comb_sum

    # 3. Two short Schroeder allpass diffusers for smooth reflection density
    for delay_ms, g in ((5.1, 0.48), (1.9, 0.45)):
        d = max(1, int(round(delay_ms * 1e-3 * sr)))
        if d < n:
            b = np.zeros(d + 1, dtype=np.float64)
            a = np.zeros(d + 1, dtype=np.float64)
            b[0] = -g
            b[d] = 1.0
            a[0] = 1.0
            a[d] = -g
            rev = lfilter(b, a, rev)

    # 4. Warm high-frequency damping on reflections so ambience is never metallic
    nyq = 0.5 * float(sr)
    damp_hz = min(4500.0, 0.40 * sr)
    if damp_hz > 200.0 and damp_hz < nyq:
        sos_lp = butter(1, damp_hz / nyq, btype="lowpass", output="sos")
        rev = sosfilt(sos_lp, rev)

    # Normalize wet level gently relative to dry RMS so wet fraction stays predictable
    rms_dry = float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_wet = float(np.sqrt(np.mean(rev * rev) + 1e-12))
    if rms_wet > 1e-9:
        rev = rev * (rms_dry / rms_wet)

    return (1.0 - wet) * x + wet * rev


def _attenuate_inter_phrase_breaths(
    audio: np.ndarray,
    sr: int,
    target_spans: Sequence[MusicalTargetSpan],
    min_gap_s: float = 0.18,
    atten_db: float = -14.0,
    apply_duration_warp: bool = False,
    fade_s: float = 0.030,
    margin_s: float = 0.015,
) -> np.ndarray:
    """Smoothly attenuate unvoiced inter-phrase pause gaps (>= min_gap_s) with raised-cosine fades."""
    x = np.asarray(audio, dtype=np.float64)
    n = len(x)
    if n == 0 or not target_spans or atten_db >= 0.0:
        return x.copy()

    sorted_spans = sorted(target_spans, key=lambda s: s.onset_s)
    out_bounds: List[Tuple[float, float]] = []
    cum_shift = 0.0
    for sp in sorted_spans:
        scale = (
            float(np.clip(sp.duration_scale, MIN_VOWEL_DURATION_SCALE, MAX_VOWEL_DURATION_SCALE))
            if apply_duration_warp
            else 1.0
        )
        v0 = float(np.clip(sp.vowel_core_start_s, sp.onset_s, sp.offset_s))
        v1 = float(np.clip(sp.vowel_core_end_s, v0, sp.offset_s))
        delta_s = (v1 - v0) * (scale - 1.0)
        out_onset = sp.onset_s + cum_shift
        out_offset = sp.offset_s + cum_shift + delta_s
        cum_shift += delta_s
        out_bounds.append((out_onset, out_offset))

    atten_lin = float(10.0 ** (float(atten_db) / 20.0))
    gain = np.ones(n, dtype=np.float64)
    dur_s = n / float(sr)

    def _apply_gap_window(g_start_s: float, g_end_s: float, fade_in_left: bool, fade_out_right: bool) -> None:
        gap_dur = g_end_s - g_start_s
        if gap_dur < min_gap_s:
            return
        m_left = min(margin_s, 0.10 * gap_dur) if fade_in_left else 0.0
        m_right = min(margin_s, 0.10 * gap_dur) if fade_out_right else 0.0
        a_s = g_start_s + m_left
        b_s = g_end_s - m_right
        if b_s <= a_s:
            return
        i0 = max(0, int(round(a_s * sr)))
        i1 = min(n, int(round(b_s * sr)))
        seg_len = i1 - i0
        if seg_len < 4:
            return

        eff_fade = min(fade_s, 0.35 * (b_s - a_s))
        n_fade = max(1, int(round(eff_fade * sr)))
        seg_gain = np.full(seg_len, atten_lin, dtype=np.float64)

        if fade_in_left and n_fade < seg_len:
            u = np.linspace(0.0, 1.0, n_fade)
            # Smooth raised-cosine from 1.0 down to atten_lin
            seg_gain[:n_fade] = atten_lin + (1.0 - atten_lin) * (0.5 * (1.0 + np.cos(np.pi * u)))
        if fade_out_right and n_fade < seg_len:
            u = np.linspace(0.0, 1.0, n_fade)
            # Smooth raised-cosine from atten_lin back up to 1.0
            seg_gain[-n_fade:] = atten_lin + (1.0 - atten_lin) * (0.5 * (1.0 - np.cos(np.pi * u)))

        gain[i0:i1] = np.minimum(gain[i0:i1], seg_gain)

    # Leading pause before first phrase
    if out_bounds[0][0] >= min_gap_s:
        _apply_gap_window(0.0, out_bounds[0][0], fade_in_left=False, fade_out_right=True)

    # Inter-phrase pauses between consecutive spans
    for idx in range(len(out_bounds) - 1):
        _apply_gap_window(out_bounds[idx][1], out_bounds[idx + 1][0], fade_in_left=True, fade_out_right=True)

    # Trailing pause after last phrase
    if dur_s - out_bounds[-1][1] >= min_gap_s:
        _apply_gap_window(out_bounds[-1][1], dur_s, fade_in_left=True, fade_out_right=False)

    return x * gain


def _apply_studio_vocal_polish(
    audio: np.ndarray,
    sr: int,
    target_spans: Sequence[MusicalTargetSpan],
    apply_duration_warp: bool = True,
    presence_gain: float = 0.28,
    presence_db: Optional[float] = None,
    lowpass_hz: Optional[float] = None,
    reverb_wet: float = 0.11,
    peak_ceiling: float = 0.95,
) -> Tuple[np.ndarray, float, List[str]]:
    """Apply singing envelope swell, genre EQ/lowpass warmth, breath attenuation, room ambience, and peak limiting."""
    y = np.asarray(audio, dtype=np.float64).copy()
    n = len(y)
    warnings: List[str] = []
    if n == 0:
        return y.astype(np.float32), 0.0, warnings

    # 1. Gentle amplitude-swell shaping on held notes (>= 0.30 s output duration)
    if target_spans and n >= 64:
        sorted_spans = sorted(target_spans, key=lambda s: s.onset_s)
        gain = np.ones(n, dtype=np.float64)
        cum_shift = 0.0
        for idx, sp in enumerate(sorted_spans):
            scale = (
            float(np.clip(sp.duration_scale, MIN_VOWEL_DURATION_SCALE, MAX_VOWEL_DURATION_SCALE))
            if apply_duration_warp
            else 1.0
        )
            v0 = float(np.clip(sp.vowel_core_start_s, sp.onset_s, sp.offset_s))
            v1 = float(np.clip(sp.vowel_core_end_s, v0, sp.offset_s))
            delta_s = (v1 - v0) * (scale - 1.0)
            out_onset = sp.onset_s + cum_shift
            out_v0 = v0 + cum_shift
            out_v1 = v1 + cum_shift + delta_s
            out_offset = sp.offset_s + cum_shift + delta_s
            cum_shift += delta_s

            out_dur = out_offset - out_onset
            if out_dur >= 0.30:
                i0 = max(0, int(round(out_v0 * sr)))
                i1 = min(n, int(round(out_v1 * sr)))
                if i1 - i0 >= 16:
                    u = np.linspace(0.0, 1.0, i1 - i0)
                    # Subtle +0.8 dB warm vocal swell across sustained vowel core
                    swell = 1.0 + 0.10 * (np.sin(np.pi * u) ** 1.2)
                    gain[i0:i1] *= swell

                # Smooth phrase-end release taper so held notes don't cut off abruptly
                next_gap = (
                    (sorted_spans[idx + 1].onset_s - sp.offset_s)
                    if idx + 1 < len(sorted_spans)
                    else float("inf")
                )
                if next_gap >= 0.12:
                    r1 = min(n, int(round(out_offset * sr)))
                    r0 = max(0, r1 - int(round(0.035 * sr)))
                    if r1 - r0 >= 8:
                        u_rel = np.linspace(0.0, 1.0, r1 - r0)
                        taper = 0.84 + 0.16 * (0.5 * (1.0 + np.cos(np.pi * u_rel)))
                        gain[r0:r1] *= taper

        # Smooth gain envelope over ~12 ms to guarantee zero clicks
        win = max(1, int(round(0.012 * sr)))
        if win > 1 and win < n:
            kernel = np.ones(win, dtype=np.float64) / float(win)
            gain = np.convolve(gain, kernel, mode="same")
            gain[:win] = np.maximum(gain[:win], 0.85)
            gain[-win:] = np.maximum(gain[-win:], 0.80)
        y *= gain

    # 2. Genre-aware vocal-presence EQ, optional lowpass warmth, and DC/sub-80 Hz cleanup
    eff_presence = (
        max(0.0, float(10.0 ** (float(presence_db) / 20.0) - 1.0))
        if presence_db is not None
        else max(0.0, float(presence_gain))
    )
    nyq = 0.5 * float(sr)
    if n >= 32 and nyq > 3500.0 and eff_presence > 0.0:
        lo_hz = 2100.0 / nyq
        hi_hz = min(4800.0, 0.85 * nyq) / nyq
        if 0.01 < lo_hz < hi_hz < 0.99:
            sos_pres = butter(2, [lo_hz, hi_hz], btype="bandpass", output="sos")
            y = y + eff_presence * sosfilt(sos_pres, y)

    if n >= 32 and lowpass_hz is not None and 200.0 < float(lowpass_hz) < 0.95 * nyq:
        sos_lp = butter(2, float(lowpass_hz) / nyq, btype="lowpass", output="sos")
        y = sosfilt(sos_lp, y)

    if n >= 32 and nyq > 200.0:
        sos_hp = butter(2, 80.0 / nyq, btype="highpass", output="sos")
        y = sosfilt(sos_hp, y)

    # 2.5. Attenuate unvoiced inter-phrase breaths BEFORE studio reverb so inhale gasps are never boosted
    if target_spans and n >= 64:
        y = _attenuate_inter_phrase_breaths(
            y,
            sr,
            target_spans,
            min_gap_s=0.18,
            atten_db=-14.0,
            apply_duration_warp=apply_duration_warp,
        )

    # 3. Subtle natural vocal room ambience
    if reverb_wet > 0.0:
        y = _vocal_room_reverb(y, sr, wet=reverb_wet)

    # 4. Safe soft-knee peak limiting (<= 0.95)
    knee = 0.88
    headroom = max(0.01, peak_ceiling - knee)
    peak_raw = float(np.max(np.abs(y))) if n else 0.0
    if peak_raw > knee:
        abs_y = np.abs(y)
        excess = np.maximum(0.0, abs_y - knee)
        limited_abs = np.where(abs_y > knee, knee + headroom * np.tanh(excess / headroom), abs_y)
        y = np.sign(y) * limited_abs
        warnings.append(f"Soft-knee peak limiter engaged (raw peak {peak_raw:.3f} -> <= {peak_ceiling:.2f}).")

    peak = float(np.max(np.abs(y))) if n else 0.0
    if peak > peak_ceiling:
        y = y * (peak_ceiling / peak)
        peak = peak_ceiling

    return y.astype(np.float32), peak, warnings


def apply_clarity_polish(
    audio: np.ndarray,
    sr: int,
    use_neural: bool = True,
    peak_ceiling: float = 0.95,
) -> Tuple[np.ndarray, List[str]]:
    """Apply gentle de-harshing / dynamic clarity EQ plus optional neural vocal enhancer hook if installed."""
    x = np.asarray(audio, dtype=np.float64)
    n = len(x)
    warnings: List[str] = []
    if n < 64:
        return x.astype(np.float32), warnings

    y = x.copy()
    nyq = 0.5 * float(sr)
    rms_in = float(np.sqrt(np.mean(x * x) + 1e-12))

    # 1. Dynamic de-harshing in 2.8-4.2 kHz (tames TD-PSOLA/WORLD metallic buzz without dulling diction)
    if nyq > 4500.0:
        sos_harsh = butter(2, [2800.0 / nyq, 4200.0 / nyq], btype="bandpass", output="sos")
        harsh_band = sosfilt(sos_harsh, y)
        harsh_ratio = float(np.sqrt(np.mean(harsh_band * harsh_band) + 1e-12)) / max(rms_in, 1e-12)
        # Scale cut gently between -0.6 dB and -2.2 dB depending on harshness prominence
        cut_frac = float(np.clip((harsh_ratio - 0.12) / 0.35, 0.0, 1.0))
        cut_gain = 0.07 + 0.16 * cut_frac
        y = y - cut_gain * harsh_band

    # 2. Gentle boxiness cleanup in 260-440 Hz (-0.9 dB)
    if nyq > 1000.0:
        sos_mud = butter(2, [260.0 / nyq, 440.0 / nyq], btype="bandpass", output="sos")
        y = y - 0.10 * sosfilt(sos_mud, y)

    # 3. Subtle upper-air clarity sheen (5.5-9.0 kHz) when sample rate supports it
    if nyq > 6200.0:
        air_hi = min(9000.0, 0.90 * nyq)
        if air_hi > 5800.0:
            sos_air = butter(2, [5500.0 / nyq, air_hi / nyq], btype="bandpass", output="sos")
            y = y + 0.12 * sosfilt(sos_air, y)

    # Match RMS gently so clarity EQ stays loudness-neutral
    rms_out = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms_out > 1e-9 and rms_in > 1e-9:
        y = y * (rms_in / rms_out)

    # 4. Optional external neural vocal enhancer hook (clean no-op if not installed)
    if use_neural:
        if importlib.util.find_spec("resemble_enhance") is not None:
            try:
                import torch
                from resemble_enhance.enhancer.inference import denoise as _resemble_denoise

                device = "cuda" if torch.cuda.is_available() else "cpu"
                enh_t, enh_sr = _resemble_denoise(torch.from_numpy(y.astype(np.float32)), sr, device)
                enh_np = enh_t.detach().cpu().numpy().astype(np.float64)
                if enh_sr == sr and len(enh_np) > 0 and np.isfinite(enh_np).all():
                    y = enh_np
            except Exception as exc:
                warnings.append(f"Optional resemble_enhance hook skipped: {exc}")

    # Soft ceiling guard
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > peak_ceiling:
        y = y * (peak_ceiling / peak)

    return y.astype(np.float32), warnings


def synthesize_parselmouth_psola(
    audio: np.ndarray,
    sr: int,
    target_spans: Sequence[MusicalTargetSpan],
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    apply_duration_warp: bool = True,
    apply_studio_polish: bool = True,
    fmin: float = 65.0,
    fmax: float = 880.0,
    genre: str = "pop",
    max_up_st: Optional[float] = None,
    clarity_enhance: bool = False,
) -> Tuple[np.ndarray, SynthesisReport]:
    """Re-synthesize vocal waveform with Parselmouth TD-PSOLA PitchTier and DurationTier."""
    import parselmouth
    from parselmouth.praat import call

    profile = get_genre_profile(genre)
    x = np.asarray(audio, dtype=np.float64)
    in_dur = float(len(x) / sr)
    warnings: List[str] = []

    if not target_spans:
        warnings.append("No target spans provided; returning input audio unchanged.")
        return x.astype(np.float32), SynthesisReport(
            backend="parselmouth_psola",
            sample_rate=sr,
            input_duration_s=round(in_dur, 4),
            output_duration_s=round(in_dur, 4),
            spans_applied=0,
            peak_amplitude=round(float(np.max(np.abs(x))) if len(x) else 0.0, 4),
            warnings=warnings,
        )

    # Pre-synthesis 85 Hz high-pass filter removes rumble & stabilizes glottal pulse detection
    x_clean = _highpass_filter(x, sr, cutoff_hz=85.0)
    snd = parselmouth.Sound(x_clean, sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", 0.01, float(fmin), float(fmax))
    pitch_tier = call("Create PitchTier", "bpdr_sts_pitch", 0.0, in_dur)

    # Clean F0 contour and build expressive singing target F0 curve using genre profile
    _, clean_v = _clean_f0_contour(times_s, f0_hz, voiced, fmin=fmin, fmax=fmax)
    target_curve = _build_target_f0_curve(
        times_s,
        f0_hz,
        voiced,
        target_spans,
        vibrato_cents=profile.vibrato_cents,
        vibrato_hz=profile.vibrato_hz,
        scoop_cents=profile.scoop_cents,
        max_up_st=max_up_st,
        use_duration_scale=apply_duration_warp,
    )
    v = clean_v & np.isfinite(target_curve) & (target_curve > 0)
    for t_val, f_val in zip(times_s[v], target_curve[v]):
        call(pitch_tier, "Add point", float(t_val), float(np.clip(f_val, fmin, fmax)))

    call([manip, pitch_tier], "Replace pitch tier")

    if apply_duration_warp:
        dur_tier = call("Create DurationTier", "bpdr_sts_dur", 0.0, in_dur)
        last_t = 0.0
        for sp in sorted(target_spans, key=lambda s: s.onset_s):
            scale = float(np.clip(sp.duration_scale, MIN_VOWEL_DURATION_SCALE, MAX_VOWEL_DURATION_SCALE))
            v0 = max(last_t + 0.002, sp.vowel_core_start_s)
            v1 = min(in_dur - 0.003, sp.vowel_core_end_s)
            if v1 <= v0 + 0.005:
                continue
            ramp = min(0.008, 0.22 * (v1 - v0))
            t_pre = max(last_t + 0.0005, v0)
            t_in = max(t_pre + 0.0005, v0 + ramp)
            t_out = max(t_in + 0.001, v1 - ramp)
            t_post = min(in_dur - 0.0005, max(t_out + 0.0005, v1))
            if t_post <= t_pre + 0.002:
                continue
            # Keep strictly 1.0x outside vowel cores [v0, v1]; smoothly stretch vowel core up to 2.0x
            call(dur_tier, "Add point", float(t_pre), 1.0)
            call(dur_tier, "Add point", float(t_in), scale)
            call(dur_tier, "Add point", float(t_out), scale)
            call(dur_tier, "Add point", float(t_post), 1.0)
            last_t = t_post
        call([manip, dur_tier], "Replace duration tier")

    res_snd = call(manip, "Get resynthesis (overlap-add)")
    y = np.asarray(res_snd.values[0], dtype=np.float32)

    if apply_studio_polish:
        y, peak, polish_warnings = _apply_studio_vocal_polish(
            y,
            sr,
            target_spans,
            apply_duration_warp=apply_duration_warp,
            presence_db=profile.presence_db,
            lowpass_hz=profile.lowpass_hz,
            reverb_wet=profile.reverb_wet,
            peak_ceiling=0.95,
        )
        warnings.extend(polish_warnings)
    else:
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak > 0.95:
            y = (y * (0.95 / peak)).astype(np.float32)
            peak = 0.95
            warnings.append("Output peak normalized to 0.95 to prevent clipping.")

    if clarity_enhance:
        y, clarity_warnings = apply_clarity_polish(y, sr, peak_ceiling=0.95)
        warnings.extend(clarity_warnings)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0

    return y, SynthesisReport(
        backend="parselmouth_psola",
        sample_rate=sr,
        input_duration_s=round(in_dur, 4),
        output_duration_s=round(float(len(y) / sr), 4),
        spans_applied=len(target_spans),
        peak_amplitude=round(peak, 4),
        warnings=warnings,
    )


def _warp_world_features(
    t_w: np.ndarray,
    f0_w: np.ndarray,
    sp: np.ndarray,
    ap: np.ndarray,
    target_spans: Sequence[MusicalTargetSpan],
    frame_period_ms: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample WORLD (f0, sp, ap) onto a vowel-core time-stretched axis."""
    n_in = len(t_w)
    if n_in < 2 or not target_spans:
        return (
            np.ascontiguousarray(f0_w, dtype=np.float64),
            np.ascontiguousarray(sp, dtype=np.float64),
            np.ascontiguousarray(ap, dtype=np.float64),
        )

    dt = float(frame_period_ms) / 1000.0
    in_knots: List[float] = [0.0]
    out_knots: List[float] = [0.0]
    cum_shift = 0.0
    last_in = 0.0

    for span in sorted(target_spans, key=lambda s: s.onset_s):
        scale = float(np.clip(span.duration_scale, MIN_VOWEL_DURATION_SCALE, MAX_VOWEL_DURATION_SCALE))
        v0 = float(np.clip(span.vowel_core_start_s, max(last_in, span.onset_s), span.offset_s))
        v1 = float(np.clip(span.vowel_core_end_s, v0, span.offset_s))
        if v1 <= v0 + 1e-4 or abs(scale - 1.0) < 1e-3:
            continue
        if v0 > last_in + 1e-5:
            in_knots.append(v0)
            out_knots.append(v0 + cum_shift)
        cum_shift += (v1 - v0) * (scale - 1.0)
        in_knots.append(v1)
        out_knots.append(v1 + cum_shift)
        last_in = v1

    t_end = float(t_w[-1])
    if t_end > last_in + 1e-5:
        in_knots.append(t_end)
        out_knots.append(t_end + cum_shift)

    if len(in_knots) < 2 or abs(cum_shift) < 1e-4:
        return (
            np.ascontiguousarray(f0_w, dtype=np.float64),
            np.ascontiguousarray(sp, dtype=np.float64),
            np.ascontiguousarray(ap, dtype=np.float64),
        )

    out_dur = out_knots[-1]
    t_out = np.arange(0.0, out_dur + 0.5 * dt, dt, dtype=np.float64)
    t_src = np.interp(t_out, out_knots, in_knots)
    idx_f = np.clip(t_src / dt, 0.0, float(n_in - 1))
    i0 = np.floor(idx_f).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    frac_1d = idx_f - i0
    frac_2d = frac_1d[:, None]

    sp_out = np.ascontiguousarray((1.0 - frac_2d) * sp[i0] + frac_2d * sp[i1], dtype=np.float64)
    ap_out = np.ascontiguousarray((1.0 - frac_2d) * ap[i0] + frac_2d * ap[i1], dtype=np.float64)

    f0_0 = f0_w[i0]
    f0_1 = f0_w[i1]
    both_v = (f0_0 > 0.0) & (f0_1 > 0.0)
    nearest_f0 = np.where(frac_1d < 0.5, f0_0, f0_1)
    interp_f0 = np.exp(
        (1.0 - frac_1d) * np.log(np.maximum(f0_0, 1e-6)) + frac_1d * np.log(np.maximum(f0_1, 1e-6))
    )
    f0_out = np.ascontiguousarray(np.where(both_v, interp_f0, nearest_f0), dtype=np.float64)
    return f0_out, sp_out, ap_out


def synthesize_world(
    audio: np.ndarray,
    sr: int,
    target_spans: Sequence[MusicalTargetSpan],
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    apply_duration_warp: bool = True,
    apply_studio_polish: bool = True,
    genre: str = "pop",
    max_up_st: Optional[float] = None,
    clarity_enhance: bool = False,
) -> Tuple[np.ndarray, SynthesisReport]:
    """Re-synthesize vocal waveform using WORLD vocoder with optional vowel-core time-stretching."""
    import pyworld as pw

    profile = get_genre_profile(genre)
    x = np.ascontiguousarray(
        _highpass_filter(np.asarray(audio, dtype=np.float64), sr, cutoff_hz=85.0),
        dtype=np.float64,
    )
    in_dur = float(len(x) / sr)
    frame_period_ms = 10.0
    _f0, t_w = pw.dio(x, sr, frame_period=frame_period_ms)
    f0_w = pw.stonemask(x, _f0, t_w, sr)
    sp = pw.cheaptrick(x, f0_w, t_w, sr)
    ap = pw.d4c(x, f0_w, t_w, sr)

    v_w = f0_w > 0
    target_curve = _build_target_f0_curve(
        t_w,
        np.where(v_w, f0_w, np.nan),
        v_w,
        target_spans,
        vibrato_cents=profile.vibrato_cents,
        vibrato_hz=profile.vibrato_hz,
        scoop_cents=profile.scoop_cents,
        max_up_st=max_up_st,
        use_duration_scale=apply_duration_warp,
    )
    new_f0 = np.where(v_w & np.isfinite(target_curve), target_curve, 0.0)
    if apply_duration_warp and target_spans:
        new_f0, sp, ap = _warp_world_features(
            t_w, new_f0, sp, ap, target_spans, frame_period_ms=frame_period_ms
        )
    y = pw.synthesize(new_f0, sp, ap, sr, frame_period=frame_period_ms).astype(np.float32)

    warnings: List[str] = []
    if apply_studio_polish:
        y, peak, polish_warnings = _apply_studio_vocal_polish(
            y,
            sr,
            target_spans,
            apply_duration_warp=apply_duration_warp,
            presence_db=profile.presence_db,
            lowpass_hz=profile.lowpass_hz,
            reverb_wet=profile.reverb_wet,
            peak_ceiling=0.95,
        )
        warnings.extend(polish_warnings)
    else:
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak > 0.95:
            y = (y * (0.95 / peak)).astype(np.float32)
            peak = 0.95
            warnings.append("Output peak normalized to 0.95 to prevent clipping.")

    if clarity_enhance:
        y, clarity_warnings = apply_clarity_polish(y, sr, peak_ceiling=0.95)
        warnings.extend(clarity_warnings)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0

    return y, SynthesisReport(
        backend="world",
        sample_rate=sr,
        input_duration_s=round(in_dur, 4),
        output_duration_s=round(float(len(y) / sr), 4),
        spans_applied=len(target_spans),
        peak_amplitude=round(peak, 4),
        warnings=warnings,
    )


def musicalize_waveform(
    audio: np.ndarray,
    sr: int,
    target_spans: Sequence[MusicalTargetSpan],
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    backend: str = "parselmouth",
    apply_duration_warp: bool = True,
    apply_studio_polish: bool = True,
    genre: str = "pop",
    max_up_st: Optional[float] = None,
    clarity_enhance: bool = False,
) -> Tuple[np.ndarray, SynthesisReport]:
    """Unified entry point for BPDR-STS waveform re-synthesis."""
    avail = available_backends()
    if backend == "world":
        if not avail["world"]:
            raise RuntimeError("pyworld backend requested but pyworld is not installed.")
        return synthesize_world(
            audio,
            sr,
            target_spans,
            times_s,
            f0_hz,
            voiced,
            apply_duration_warp=apply_duration_warp,
            apply_studio_polish=apply_studio_polish,
            genre=genre,
            max_up_st=max_up_st,
            clarity_enhance=clarity_enhance,
        )
    if backend == "parselmouth":
        if not avail["parselmouth"]:
            raise RuntimeError("parselmouth backend requested but praat-parselmouth is not installed.")
        return synthesize_parselmouth_psola(
            audio,
            sr,
            target_spans,
            times_s,
            f0_hz,
            voiced,
            apply_duration_warp=apply_duration_warp,
            apply_studio_polish=apply_studio_polish,
            genre=genre,
            max_up_st=max_up_st,
            clarity_enhance=clarity_enhance,
        )
    raise ValueError(f"Unknown vocoder backend: {backend}")
