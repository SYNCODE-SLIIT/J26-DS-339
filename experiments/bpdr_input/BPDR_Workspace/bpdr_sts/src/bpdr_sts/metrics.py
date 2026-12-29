"""Independent, non-circular evaluation metrics for BPDR-STS."""

from typing import Any, Dict, List, Optional, Sequence
import math
import re
import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly
from scipy.stats import spearmanr, wilcoxon

from .contracts import MusicalTargetSpan
from .decomposition import SCALES, extract_f0_independent
from .gate import compute_plateau_fraction


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _compute_mean_mfcc(
    audio: np.ndarray,
    sr: int,
    n_mfcc: int = 13,
    n_mels: int = 26,
    win_s: float = 0.025,
    hop_s: float = 0.010,
) -> np.ndarray:
    """Compute energy-weighted mean MFCC (C1..C_n_mfcc) over active frames (pure numpy/scipy)."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(x) == 0 or sr <= 0:
        return np.zeros(n_mfcc, dtype=np.float64)

    win_len = max(32, int(round(win_s * sr)))
    hop_len = max(16, int(round(hop_s * sr)))
    n_fft = 1
    while n_fft < win_len:
        n_fft <<= 1

    if len(x) < win_len:
        x = np.pad(x, (0, win_len - len(x)))

    n_frames = 1 + (len(x) - win_len) // hop_len
    idx = np.arange(win_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    frames = x[idx]
    window = np.hanning(win_len)
    spec = np.abs(np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)) ** 2

    # Build triangular Mel filterbank (80 Hz .. min(8000, sr/2) Hz)
    f_min = 80.0
    f_max = min(8000.0, 0.5 * sr)
    mel_pts = np.linspace(_hz_to_mel(np.array([f_min]))[0], _hz_to_mel(np.array([f_max]))[0], n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bins = np.clip(bins, 0, spec.shape[1] - 1)

    fb = np.zeros((n_mels, spec.shape[1]), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / float(center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / float(right - center)
        elif center == left and center < spec.shape[1]:
            fb[m - 1, center] = 1.0

    mel_energy = np.maximum(spec @ fb.T, 1e-12)
    log_mel = np.log(mel_energy)
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, 1 : n_mfcc + 1]

    # Select active frames (within 35 dB of peak frame energy) so silence does not dilute speaker timbre
    frame_energy = np.mean(frames ** 2, axis=1)
    peak_e = float(np.max(frame_energy)) if len(frame_energy) else 0.0
    if peak_e <= 1e-12:
        return np.zeros(n_mfcc, dtype=np.float64)
    active = frame_energy >= (peak_e * (10.0 ** (-35.0 / 10.0)))
    if not np.any(active):
        active = np.ones(len(frame_energy), dtype=bool)
    return np.mean(mfccs[active], axis=0)


def compute_mfcc_cosine_similarity(orig_audio: np.ndarray, synth_audio: np.ndarray, sr: int) -> float:
    """Independent speaker-timbre preservation score via MFCC (C1..C13) cosine similarity."""
    m_o = _compute_mean_mfcc(orig_audio, sr)
    m_s = _compute_mean_mfcc(synth_audio, sr)
    denom = float(np.linalg.norm(m_o) * np.linalg.norm(m_s))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(m_o, m_s) / denom, -1.0, 1.0))


def compute_melodic_interval_std(midi_values: Sequence[float]) -> float:
    """Std of consecutive note-to-note semitone intervals (catches monotone collapse objectively)."""
    if len(midi_values) < 3:
        return 0.0
    diffs = np.diff(np.asarray(midi_values, dtype=np.float64))
    return float(np.std(diffs))


def _intra_syllable_f0_std_cents(
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    spans: Sequence[MusicalTargetSpan],
) -> float:
    stds: List[float] = []
    v = np.asarray(voiced, dtype=bool) & np.isfinite(f0_hz) & (f0_hz > 0)
    for sp in spans:
        m = v & (times_s >= sp.onset_s) & (times_s <= sp.offset_s)
        if int(np.sum(m)) >= 3:
            cents = 1200.0 * np.log2(f0_hz[m] / 440.0)
            stds.append(float(np.std(cents)))
    return float(np.median(stds)) if stds else 0.0


def _best_scale_adherence(midi_values: Sequence[float], tol_semitones: float = 0.25) -> float:
    if not midi_values:
        return 0.0
    best = 0.0
    for tonic in range(12):
        for intervals in (SCALES["major"], SCALES["minor"]):
            pcs = {(tonic + iv) % 12 for iv in intervals}
            hits = sum(1 for m in midi_values if min(min((m - pc) % 12, (pc - m) % 12) for pc in pcs) <= tol_semitones)
            best = max(best, hits / len(midi_values))
    return float(best)


def evaluate_musicalization(
    orig_audio: np.ndarray,
    synth_audio: np.ndarray,
    sr: int,
    target_spans: Sequence[MusicalTargetSpan],
) -> Dict[str, Any]:
    """Compute independent singability and prosody-preservation metrics."""
    t_o, f0_o, v_o, tracker_o = extract_f0_independent(orig_audio, sr)
    t_s, f0_s, v_s, tracker_s = extract_f0_independent(synth_audio, sr)

    plat_o = compute_plateau_fraction(t_o, f0_o, v_o)
    plat_s = compute_plateau_fraction(t_s, f0_s, v_s)

    std_o = _intra_syllable_f0_std_cents(t_o, f0_o, v_o, target_spans)
    # Parselmouth DurationTier stretches only [vowel_core_start_s, vowel_core_end_s] by duration_scale
    scaled_spans: List[MusicalTargetSpan] = []
    cum_shift = 0.0
    for sp in target_spans:
        vowel_dur = max(0.0, sp.vowel_core_end_s - sp.vowel_core_start_s)
        delta_s = vowel_dur * (sp.duration_scale - 1.0)
        dur_out = (sp.offset_s - sp.onset_s) + delta_s
        scaled_spans.append(
            MusicalTargetSpan(
                span_id=sp.span_id,
                onset_s=sp.onset_s + cum_shift,
                offset_s=sp.onset_s + cum_shift + dur_out,
                vowel_core_start_s=sp.vowel_core_start_s + cum_shift,
                vowel_core_end_s=sp.vowel_core_end_s + cum_shift + delta_s,
                source_f0_hz=sp.source_f0_hz,
                target_f0_hz=sp.target_f0_hz,
                target_midi=sp.target_midi,
                target_duration_s=dur_out,
                duration_scale=sp.duration_scale,
            )
        )
        cum_shift += delta_s

    std_s = _intra_syllable_f0_std_cents(t_s, f0_s, v_s, scaled_spans)

    orig_midis: List[float] = []
    synth_midis: List[float] = []
    for sp_o, sp_s in zip(target_spans, scaled_spans):
        mo = v_o & (t_o >= sp_o.onset_s) & (t_o <= sp_o.offset_s)
        ms = v_s & (t_s >= sp_s.onset_s) & (t_s <= sp_s.offset_s)
        if mo.any() and ms.any():
            orig_midis.append(float(69.0 + 12.0 * np.log2(np.median(f0_o[mo]) / 440.0)))
            synth_midis.append(float(69.0 + 12.0 * np.log2(np.median(f0_s[ms]) / 440.0)))

    if len(orig_midis) >= 3 and np.std(orig_midis) > 1e-6 and np.std(synth_midis) > 1e-6:
        rho, _ = spearmanr(orig_midis, synth_midis)
        contour_spearman = float(rho) if np.isfinite(rho) else 0.0
    else:
        contour_spearman = 0.0

    scale_o = _best_scale_adherence(orig_midis)
    scale_s = _best_scale_adherence(synth_midis)

    interval_std_o = compute_melodic_interval_std(orig_midis)
    interval_std_s = compute_melodic_interval_std(synth_midis)
    melodic_range_s = float(np.max(synth_midis) - np.min(synth_midis)) if len(synth_midis) >= 2 else 0.0
    register_shift = (
        float(np.median(synth_midis) - np.median(orig_midis))
        if (orig_midis and synth_midis)
        else 0.0
    )
    mfcc_cos = compute_mfcc_cosine_similarity(orig_audio, synth_audio, sr)
    dur_ratio_actual = float(len(synth_audio) / max(len(orig_audio), 1))

    voiced_o = float(np.mean(v_o)) if len(v_o) else 0.0
    voiced_s = float(np.mean(v_s)) if len(v_s) else 0.0
    voiced_pres = float(voiced_s / max(voiced_o, 1e-6))

    rms_o = float(np.sqrt(np.mean(np.asarray(orig_audio, dtype=float) ** 2) + 1e-12))
    rms_s = float(np.sqrt(np.mean(np.asarray(synth_audio, dtype=float) ** 2) + 1e-12))
    rms_change_db = float(20.0 * np.log10(rms_s / rms_o))

    return {
        "tracker": tracker_s,
        "plateau_fraction_before": round(plat_o, 4),
        "plateau_fraction_after": round(plat_s, 4),
        "plateau_fraction_delta": round(plat_s - plat_o, 4),
        "intra_syllable_f0_std_cents_before": round(std_o, 2),
        "intra_syllable_f0_std_cents_after": round(std_s, 2),
        "scale_adherence_before": round(scale_o, 4),
        "scale_adherence_after": round(scale_s, 4),
        "prosodic_contour_spearman": round(contour_spearman, 4),
        "mfcc_cosine_similarity": round(mfcc_cos, 4),
        "melodic_interval_std_semitones_before": round(interval_std_o, 4),
        "melodic_interval_std_semitones_after": round(interval_std_s, 4),
        "melodic_range_semitones_after": round(melodic_range_s, 2),
        "register_shift_semitones": round(register_shift, 2),
        "duration_ratio_actual": round(dur_ratio_actual, 4),
        "voiced_preservation_ratio": round(voiced_pres, 4),
        "rms_change_db": round(rms_change_db, 2),
        "matched_syllable_count": len(synth_midis),
    }


_WHISPER_MODEL: Any = None
_WHISPER_LOAD_FAILED: bool = False


def _get_whisper_model() -> Any:
    """Lazy-load faster-whisper base.en on CPU int8 (graceful None if unavailable)."""
    global _WHISPER_MODEL, _WHISPER_LOAD_FAILED
    if _WHISPER_LOAD_FAILED:
        return None
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel  # type: ignore

        _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
        return _WHISPER_MODEL
    except Exception:
        _WHISPER_LOAD_FAILED = True
        return None


def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x) == 0 or sr <= 0 or sr == 16000:
        return x
    g = math.gcd(int(sr), 16000)
    up = 16000 // g
    down = int(sr) // g
    return np.asarray(resample_poly(x, up, down), dtype=np.float32)


def _normalize_words(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return [w for w in cleaned.split() if w]


def _word_edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ri = ref[i - 1]
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if ri == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return int(dp[n])


def compute_whisper_wer(
    orig_audio: np.ndarray,
    synth_audio: np.ndarray,
    sr: int,
) -> Optional[float]:
    """Compute ASR Word Error Rate (WER) between original and synthesized audio using faster-whisper base.en.

    Returns None gracefully if faster-whisper is unavailable or if original audio has no recognized words.
    """
    model = _get_whisper_model()
    if model is None:
        return None
    try:
        x_orig = _resample_to_16k(orig_audio, int(sr))
        x_synth = _resample_to_16k(synth_audio, int(sr))
        if len(x_orig) < 1600 or len(x_synth) < 1600:
            return None
        segs_o, _ = model.transcribe(x_orig, beam_size=1, language="en", vad_filter=False)
        ref_text = " ".join(s.text for s in segs_o)
        ref_words = _normalize_words(ref_text)
        if not ref_words:
            return None
        segs_s, _ = model.transcribe(x_synth, beam_size=1, language="en", vad_filter=False)
        hyp_text = " ".join(s.text for s in segs_s)
        hyp_words = _normalize_words(hyp_text)
        dist = _word_edit_distance(ref_words, hyp_words)
        return round(float(dist / len(ref_words)), 4)
    except Exception:
        return None


def paired_significance_test(
    vals_a: Sequence[Optional[float]],
    vals_b: Sequence[Optional[float]],
    n_boot: int = 2000,
    seed: int = 339,
) -> Dict[str, Optional[float]]:
    """Paired bootstrap 95% CI on (a - b) and two-sided Wilcoxon signed-rank p-value."""
    pairs = [
        (float(a), float(b))
        for a, b in zip(vals_a, vals_b)
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
    ]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "mean_diff": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "p_value": None,
        }
    arr_a = np.array([p[0] for p in pairs], dtype=np.float64)
    arr_b = np.array([p[1] for p in pairs], dtype=np.float64)
    diffs = arr_a - arr_b

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[k] = float(np.mean(diffs[idx]))

    if n < 2 or np.allclose(diffs, 0.0, atol=1e-12):
        p_val: Optional[float] = 1.0
    else:
        try:
            res = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
            p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
        except ValueError:
            p_val = 1.0

    return {
        "n": int(n),
        "mean_a": round(float(np.mean(arr_a)), 4),
        "mean_b": round(float(np.mean(arr_b)), 4),
        "mean_diff": round(float(np.mean(diffs)), 4),
        "ci95_lo": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(boot_means, 97.5)), 4),
        "p_value": round(p_val, 6) if p_val is not None else None,
    }
