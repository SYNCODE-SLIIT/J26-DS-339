"""Disentangled boundary (z_B) and prosodic pitch (z_P) extraction plus heuristic Phase 0 planner."""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.signal import find_peaks

from .contracts import MusicalTargetSpan, SyllableSpan

SCALES: Dict[str, List[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "pentatonic": [0, 2, 4, 7, 9],
}


def extract_f0_independent(
    audio: np.ndarray,
    sr: int,
    hop_s: float = 0.01,
    fmin: float = 65.0,
    fmax: float = 880.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Extract F0 track using Parselmouth (preferred) or librosa.pyin fallback."""
    x = np.asarray(audio, dtype=np.float64)
    try:
        import parselmouth

        snd = parselmouth.Sound(x, sampling_frequency=float(sr))
        pitch = snd.to_pitch(time_step=float(hop_s), pitch_floor=float(fmin), pitch_ceiling=float(fmax))
        times_s = np.asarray(pitch.xs(), dtype=float)
        f0_hz = np.asarray(pitch.selected_array["frequency"], dtype=float)
        voiced = np.isfinite(f0_hz) & (f0_hz > 0.0)
        f0_hz = np.where(voiced, f0_hz, np.nan)
        return times_s, f0_hz, voiced, "parselmouth"
    except ImportError:
        import librosa

        hop_len = max(64, int(round(hop_s * sr)))
        f0_hz, voiced_flag, _ = librosa.pyin(
            x.astype(np.float32),
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=2048,
            hop_length=hop_len,
        )
        times_s = librosa.times_like(f0_hz, sr=sr, hop_length=hop_len)
        voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0_hz) & (f0_hz > 0.0)
        f0_hz = np.where(voiced, f0_hz, np.nan)
        return times_s, f0_hz, voiced, "librosa_pyin"


def _frame_rms_db(audio: np.ndarray, sr: int, hop_s: float = 0.02, win_s: float = 0.04) -> Tuple[np.ndarray, np.ndarray]:
    hop = max(1, int(round(hop_s * sr)))
    win = max(hop, int(round(win_s * sr)))
    if len(audio) < win:
        pad = np.pad(audio, (0, win - len(audio)))
        rms = float(np.sqrt(np.mean(pad * pad) + 1e-12))
        return np.array([0.5 * len(audio) / sr]), np.array([20.0 * np.log10(max(rms, 1e-9))])

    n_frames = 1 + (len(audio) - win) // hop
    times = (np.arange(n_frames) * hop + 0.5 * win) / float(sr)
    db = np.empty(n_frames, dtype=float)
    for i in range(n_frames):
        seg = audio[i * hop : i * hop + win]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        db[i] = 20.0 * np.log10(max(rms, 1e-9))
    return times, db


def refine_vowel_core_bounds(
    audio: np.ndarray,
    sr: int,
    onset_s: float,
    offset_s: float,
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    min_core_s: float = 0.025,
) -> Tuple[float, float]:
    """Refine [onset_s, offset_s] to the steady voiced vowel nucleus using short-frame ZCR and spectral flux.

    Trims high-ZCR / high-flux consonant edges (e.g., s, sh, t, k, f, th, r, l) while enforcing
    a minimum core duration of min_core_s (0.025 s), falling back to an interior slice if short.
    """
    onset = float(onset_s)
    offset = float(max(onset_s, offset_s))
    dur = offset - onset
    if dur <= min_core_s or sr <= 0:
        return onset, offset

    # Conservative interior fallback when span is too short or trimming collapses
    fb_start = min(offset, onset + min(0.035, 0.20 * dur))
    fb_end = max(fb_start + min(min_core_s, max(0.0, offset - fb_start)), offset - min(0.025, 0.15 * dur))
    fb_end = min(offset, max(fb_start, fb_end))
    if fb_end - fb_start < min_core_s and dur >= min_core_s:
        mid = 0.5 * (onset + offset)
        fb_start = max(onset, mid - 0.5 * min_core_s)
        fb_end = min(offset, fb_start + min_core_s)

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(x) == 0 or dur < 0.045:
        return float(fb_start), float(fb_end)

    i0 = max(0, int(round(onset * sr)))
    i1 = min(len(x), int(round(offset * sr)))
    seg = x[i0:i1]
    win = max(16, int(round(0.015 * sr)))
    hop = max(8, int(round(0.005 * sr)))
    if len(seg) < win + hop:
        return float(fb_start), float(fb_end)

    n_frames = 1 + (len(seg) - win) // hop
    if n_frames < 3:
        return float(fb_start), float(fb_end)

    frame_t = (i0 + np.arange(n_frames) * hop + 0.5 * win) / float(sr)
    n_fft = 1
    while n_fft < win:
        n_fft <<= 1
    hann = np.hanning(win)

    zcr_hz = np.empty(n_frames, dtype=np.float64)
    rms = np.empty(n_frames, dtype=np.float64)
    spec_norm = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float64)

    for k in range(n_frames):
        fr = seg[k * hop : k * hop + win]
        rms[k] = float(np.sqrt(np.mean(fr * fr) + 1e-12))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(fr)))))
        zcr_hz[k] = zcr * (0.5 * float(sr))
        mag = np.abs(np.fft.rfft(fr * hann, n=n_fft))
        mag_norm = float(np.linalg.norm(mag))
        spec_norm[k] = mag / max(mag_norm, 1e-9)

    flux = np.zeros(n_frames, dtype=np.float64)
    if n_frames > 1:
        diffs = np.linalg.norm(spec_norm[1:] - spec_norm[:-1], axis=1)
        flux[1:] = diffs
        flux[0] = diffs[0]

    # Interpolate voicing onto short frames
    t_f0 = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
    if len(t_f0) > 0 and np.any(v):
        frame_voiced = np.interp(frame_t, t_f0, v.astype(np.float64)) >= 0.45
    else:
        frame_voiced = np.ones(n_frames, dtype=bool)

    max_rms = float(np.max(rms)) if n_frames > 0 else 0.0
    if max_rms <= 1e-9:
        return float(fb_start), float(fb_end)

    ref_mask = frame_voiced & (rms >= 0.20 * max_rms)
    if int(np.sum(ref_mask)) < 2:
        ref_mask = rms >= 0.20 * max_rms
    if not np.any(ref_mask):
        return float(fb_start), float(fb_end)

    ref_zcr = float(np.percentile(zcr_hz[ref_mask], 25))
    zcr_thresh = max(1200.0, ref_zcr * 2.2 + 350.0)

    ref_flux = float(np.percentile(flux[ref_mask], 30))
    flux_iqr = max(float(np.percentile(flux[ref_mask], 75) - np.percentile(flux[ref_mask], 25)), 0.05)
    flux_thresh = max(ref_flux + 1.8 * flux_iqr, ref_flux * 2.2 + 0.08)

    is_vowel = frame_voiced & (zcr_hz <= zcr_thresh) & (flux <= flux_thresh) & (rms >= 0.15 * max_rms)

    # Fill isolated 1-frame blips inside an otherwise steady vowel nucleus
    if n_frames >= 3:
        filled = is_vowel.copy()
        for k in range(1, n_frames - 1):
            if not is_vowel[k] and is_vowel[k - 1] and is_vowel[k + 1]:
                filled[k] = True
        is_vowel = filled

    # Select longest contiguous steady vowel run
    best_lo, best_hi = -1, -1
    cur_lo = -1
    for k in range(n_frames):
        if is_vowel[k]:
            if cur_lo < 0:
                cur_lo = k
            if (k - cur_lo) > (best_hi - best_lo):
                best_lo, best_hi = cur_lo, k
        else:
            cur_lo = -1

    if best_lo < 0:
        return float(fb_start), float(fb_end)

    v_start = float(np.clip(frame_t[best_lo], onset, offset))
    v_end = float(np.clip(frame_t[best_hi], v_start, offset))

    if (v_end - v_start) < min_core_s:
        # Center a min_core_s window on the lowest-ZCR vowel frame inside [onset, offset]
        cand_idx = np.flatnonzero(is_vowel)
        center_idx = int(cand_idx[np.argmin(zcr_hz[cand_idx])])
        center_t = float(frame_t[center_idx])
        v_start = max(onset, min(offset - min_core_s, center_t - 0.5 * min_core_s))
        v_end = min(offset, v_start + min_core_s)
        if (v_end - v_start) < min_core_s:
            return float(fb_start), float(fb_end)

    return float(v_start), float(v_end)


def extract_disentangled_prosody(
    audio: np.ndarray,
    sr: int,
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
) -> Dict[str, Any]:
    """Extract boundary stream (z_B: syllable spans & vowel cores) and pitch stream (z_P)."""
    x = np.asarray(audio, dtype=np.float32)
    t_f0 = np.asarray(times_s, dtype=float)
    f0 = np.asarray(f0_hz, dtype=float)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)

    if not v.any():
        return {
            "speaker_median_hz": 0.0,
            "spans": [],
            "pitch_range_semitones": 0.0,
            "phrase_boundaries": [],
            "phrase_starts": [],
            "phrase_ids": [],
            "prominence": [],
        }

    speaker_median_hz = float(np.median(f0[v]))
    et, db = _frame_rms_db(x, sr, hop_s=0.02, win_s=0.04)
    vo_e = np.interp(et, t_f0, v.astype(float)) > 0.45
    db_masked = np.where(vo_e, db, np.min(db) - 10.0)
    sm_db = np.convolve(db_masked, np.ones(3) / 3.0, mode="same")

    peaks, _ = find_peaks(sm_db, prominence=2.5, distance=5)
    peaks = [int(p) for p in peaks if vo_e[p]]

    # Fallback: if energy peaks are scarce, segment by contiguous voiced islands
    if len(peaks) < 2:
        spans: List[SyllableSpan] = []
        i = 0
        while i < len(v):
            if v[i]:
                j = i
                while j < len(v) and v[j]:
                    j += 1
                if t_f0[j - 1] - t_f0[i] >= 0.08:
                    sub_f0 = f0[i:j]
                    sub_t = t_f0[i:j]
                    med_hz = float(np.median(sub_f0))
                    rel_semi = float(12.0 * np.log2(med_hz / speaker_median_hz))
                    slope = float(np.polyfit(sub_t - sub_t[0], 12.0 * np.log2(sub_f0 / med_hz), 1)[0]) if len(sub_t) >= 3 else 0.0
                    dur = float(sub_t[-1] - sub_t[0])
                    v_start, v_end = refine_vowel_core_bounds(
                        x, sr, float(sub_t[0]), float(sub_t[-1]), t_f0, f0, v
                    )
                    spans.append(
                        SyllableSpan(
                            span_id=len(spans) + 1,
                            onset_s=round(float(sub_t[0]), 4),
                            peak_s=round(float(0.5 * (sub_t[0] + sub_t[-1])), 4),
                            offset_s=round(float(sub_t[-1]), 4),
                            duration_s=round(dur, 4),
                            vowel_core_start_s=round(v_start, 4),
                            vowel_core_end_s=round(v_end, 4),
                            median_f0_hz=round(med_hz, 3),
                            rel_semitones=round(rel_semi, 3),
                            f0_slope_semi_per_s=round(slope, 3),
                            mean_energy_db=round(float(np.mean(db)), 2),
                        )
                    )
                i = j
            else:
                i += 1
        rel_all = [s.rel_semitones for s in spans]
        prange = float(max(rel_all) - min(rel_all)) if len(rel_all) >= 2 else 0.0
        phrase_info = analyze_phrase_structure(spans)
        return {
            "speaker_median_hz": round(speaker_median_hz, 3),
            "spans": spans,
            "pitch_range_semitones": round(prange, 3),
            "phrase_boundaries": phrase_info["is_phrase_end"],
            "phrase_starts": phrase_info["is_phrase_start"],
            "phrase_ids": phrase_info["phrase_id"],
            "prominence": phrase_info["prominence"],
        }

    spans = []
    for k, p in enumerate(peaks):
        lo_idx = 0 if k == 0 else int((peaks[k - 1] + p) // 2)
        hi_idx = len(et) - 1 if k == len(peaks) - 1 else int((p + peaks[k + 1]) // 2)
        lo_t = float(et[lo_idx])
        hi_t = float(et[hi_idx])
        m = (t_f0 >= lo_t) & (t_f0 <= hi_t) & v
        if int(np.sum(m)) < 3:
            continue
        sub_t = t_f0[m]
        sub_f0 = f0[m]
        onset_s = float(sub_t[0])
        offset_s = float(sub_t[-1])
        dur = max(0.04, offset_s - onset_s)
        med_hz = float(np.median(sub_f0))
        rel_semi = float(12.0 * np.log2(med_hz / speaker_median_hz))
        slope = float(np.polyfit(sub_t - onset_s, 12.0 * np.log2(sub_f0 / med_hz), 1)[0]) if len(sub_t) >= 3 else 0.0
        v_start, v_end = refine_vowel_core_bounds(x, sr, onset_s, offset_s, t_f0, f0, v)
        e_mask = (et >= onset_s) & (et <= offset_s)
        mean_db = float(np.mean(db[e_mask])) if e_mask.any() else float(sm_db[p])

        spans.append(
            SyllableSpan(
                span_id=len(spans) + 1,
                onset_s=round(onset_s, 4),
                peak_s=round(float(et[p]), 4),
                offset_s=round(offset_s, 4),
                duration_s=round(dur, 4),
                vowel_core_start_s=round(v_start, 4),
                vowel_core_end_s=round(v_end, 4),
                median_f0_hz=round(med_hz, 3),
                rel_semitones=round(rel_semi, 3),
                f0_slope_semi_per_s=round(slope, 3),
                mean_energy_db=round(mean_db, 2),
            )
        )

    rel_all = [s.rel_semitones for s in spans]
    prange = float(max(rel_all) - min(rel_all)) if len(rel_all) >= 2 else 0.0
    phrase_info = analyze_phrase_structure(spans)
    return {
        "speaker_median_hz": round(speaker_median_hz, 3),
        "spans": spans,
        "pitch_range_semitones": round(prange, 3),
        "phrase_boundaries": phrase_info["is_phrase_end"],
        "phrase_starts": phrase_info["is_phrase_start"],
        "phrase_ids": phrase_info["phrase_id"],
        "prominence": phrase_info["prominence"],
    }


def analyze_phrase_structure(
    spans: Sequence[SyllableSpan],
    pause_threshold_s: float = 0.22,
) -> Dict[str, Any]:
    """Detect phrase boundaries (pauses >= pause_threshold_s or utterance end) and syllable prominence.

    Purely speech-derived (zero target leakage).
    """
    n = len(spans)
    if n == 0:
        return {
            "preceding_pause_s": [],
            "following_pause_s": [],
            "is_phrase_start": [],
            "is_phrase_end": [],
            "phrase_id": [],
            "phrase_pos": [],
            "prominence": [],
        }

    prec_pause = [1.0] + [max(0.0, float(spans[i].onset_s - spans[i - 1].offset_s)) for i in range(1, n)]
    foll_pause = [max(0.0, float(spans[i + 1].onset_s - spans[i].offset_s)) for i in range(n - 1)] + [1.0]

    is_start = [i == 0 or prec_pause[i] >= pause_threshold_s for i in range(n)]
    is_end = [i == n - 1 or foll_pause[i] >= pause_threshold_s for i in range(n)]

    phrase_id: List[int] = []
    cur_phrase = 0
    for i in range(n):
        if i > 0 and is_start[i]:
            cur_phrase += 1
        phrase_id.append(cur_phrase)

    # Normalized position within each phrase [0.0, 1.0]
    phrase_pos = [0.5] * n
    start_idx = 0
    for i in range(n):
        if is_end[i]:
            length = i - start_idx + 1
            if length == 1:
                phrase_pos[start_idx] = 1.0
            else:
                for k in range(length):
                    phrase_pos[start_idx + k] = float(k) / float(length - 1)
            start_idx = i + 1

    # Prominence from relative energy and log-duration
    energies = np.array([float(s.mean_energy_db) for s in spans], dtype=float)
    log_durs = np.array([np.log(max(0.03, float(s.duration_s))) for s in spans], dtype=float)
    e_med = float(np.median(energies))
    e_iqr = max(float(np.percentile(energies, 75) - np.percentile(energies, 25)), 3.0)
    d_med = float(np.median(log_durs))
    d_iqr = max(float(np.percentile(log_durs, 75) - np.percentile(log_durs, 25)), 0.25)

    e_z = (energies - e_med) / e_iqr
    d_z = (log_durs - d_med) / d_iqr
    prom = np.clip(0.5 + 0.25 * (0.6 * e_z + 0.4 * d_z), 0.0, 1.0)

    return {
        "preceding_pause_s": [round(p, 4) for p in prec_pause],
        "following_pause_s": [round(p, 4) for p in foll_pause],
        "is_phrase_start": is_start,
        "is_phrase_end": is_end,
        "phrase_id": phrase_id,
        "phrase_pos": [round(p, 4) for p in phrase_pos],
        "prominence": [round(float(p), 4) for p in prom],
    }


def plan_heuristic_musical_targets(
    spans: Sequence[SyllableSpan],
    speaker_median_hz: float,
    scale: str = "major",
    bpm: float = 100.0,
    max_duration_scale: float = 2.6,
    register_lift_semitones: float = 4.5,
) -> List[MusicalTargetSpan]:
    """Map spoken syllable spans to expressive singable melodies and sustained rhythms (v2 heuristic)."""
    if not spans or speaker_median_hz <= 0:
        return []

    allowed = SCALES.get(scale, SCALES["major"])
    spoken_midi = 69.0 + 12.0 * np.log2(speaker_median_hz / 440.0)
    center_midi = int(round(spoken_midi + float(register_lift_semitones)))
    tonic_pc = center_midi % 12
    dom_pc = (tonic_pc + 7) % 12
    pool = sorted([o * 12 + tonic_pc + d for o in range(2, 8) for d in allowed])
    tonic_pool = [m for m in pool if m % 12 == tonic_pc]
    cadence_pool = [m for m in pool if m % 12 in (tonic_pc, dom_pc)]

    phrase_info = analyze_phrase_structure(spans)
    is_end = phrase_info["is_phrase_end"]
    phrase_ids = phrase_info["phrase_id"]
    phrase_pos = phrase_info["phrase_pos"]
    prominence = phrase_info["prominence"]
    last_phrase_id = phrase_ids[-1]

    rels = np.array([s.rel_semitones for s in spans], dtype=float)
    spread = max(float(np.percentile(rels, 95) - np.percentile(rels, 5)), 2.0) if len(rels) >= 2 else 2.5
    # Expand compressed spoken intonation into an expressive singing range (~9-11 semitones)
    gain = float(np.clip(10.0 / spread, 1.0, 2.4))

    eighth_s = 30.0 / float(bpm)
    targets: List[MusicalTargetSpan] = []
    prev_midi: Optional[int] = None

    for i, s in enumerate(spans):
        # Musical phrase arch: rises gently toward mid-phrase climax and settles toward cadence
        arch = 1.8 * float(np.sin(np.pi * phrase_pos[i])) - 0.4
        prom_lift = 1.2 * (float(prominence[i]) - 0.5)
        desired_midi = float(center_midi) + gain * float(s.rel_semitones) + arch + prom_lift

        if is_end[i]:
            # Final phrase or even phrases resolve onto tonic (1); odd intermediate phrases onto tonic or dominant (5)
            use_pool = tonic_pool if (phrase_ids[i] == last_phrase_id or phrase_ids[i] % 2 == 1) else cadence_pool
            target_midi = int(min(use_pool, key=lambda m: abs(m - desired_midi)))
        else:
            target_midi = int(min(pool, key=lambda m: abs(m - desired_midi)))
            # Avoid flat monotone repetition when speech pitch actually moved
            if prev_midi is not None and target_midi == prev_midi and i > 0:
                sp_delta = float(s.rel_semitones - spans[i - 1].rel_semitones)
                if abs(sp_delta) >= 0.65:
                    idx = pool.index(target_midi)
                    step = 1 if sp_delta > 0 else -1
                    new_idx = int(np.clip(idx + step, 0, len(pool) - 1))
                    target_midi = pool[new_idx]

        prev_midi = target_midi
        target_hz = float(440.0 * (2.0 ** ((target_midi - 69) / 12.0)))

        # Beat-quantized durations (~100 BPM) + phrase-final sustain (1.8x-2.6x)
        if is_end[i]:
            # Sustain phrase-final notes to quarter / dotted-quarter (0.6-1.0 s)
            desired_dur = max(2.0 * eighth_s, min(3.2 * eighth_s, s.duration_s * 2.2))
            n_eighths = max(2, int(round(desired_dur / eighth_s)))
            raw_target_dur = n_eighths * eighth_s
            scale_factor = float(np.clip(raw_target_dur / max(s.duration_s, 0.04), 1.8, max_duration_scale))
        else:
            # Singing tempo is naturally slower/more lyrical than speech (~1.35x-1.75x)
            lyrical_dur = s.duration_s * (1.35 + 0.35 * float(prominence[i]))
            n_eighths = max(1, int(round(lyrical_dur / eighth_s)))
            raw_target_dur = n_eighths * eighth_s
            scale_factor = float(np.clip(raw_target_dur / max(s.duration_s, 0.04), 0.95, min(2.0, max_duration_scale)))

        target_dur = s.duration_s * scale_factor

        targets.append(
            MusicalTargetSpan(
                span_id=s.span_id,
                onset_s=s.onset_s,
                offset_s=s.offset_s,
                vowel_core_start_s=s.vowel_core_start_s,
                vowel_core_end_s=s.vowel_core_end_s,
                source_f0_hz=s.median_f0_hz,
                target_f0_hz=round(target_hz, 3),
                target_midi=target_midi,
                target_duration_s=round(target_dur, 4),
                duration_scale=round(scale_factor, 4),
            )
        )
    return targets
