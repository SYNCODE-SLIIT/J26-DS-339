"""Universal any-background vocal pre-conditioning for BPDR-STS v3.

Provides level normalization, vocal tessitura classification, harmonic-preserving
STFT Wiener denoising, lazy HDemucs vocal isolation, and a do-no-harm universal
pre-conditioning orchestrator.
"""

from typing import Any, Dict, Optional, Tuple
import warnings

import numpy as np
from scipy.signal import butter, istft, sosfilt, sosfiltfilt, stft

from .decomposition import extract_f0_independent
from .gate import estimate_polyphony_bleed

_HDEMUCS_MODEL: Optional[Any] = None
_HDEMUCS_SAMPLE_RATE: int = 44100
_HDEMUCS_VOCALS_INDEX: int = 3


def _rms_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-18))
    return float(20.0 * np.log10(max(rms, 1e-9)))


def _highpass_filter(x: np.ndarray, sr: int, highpass_hz: float) -> np.ndarray:
    """Apply a gentle 2nd-order Butterworth high-pass filter."""
    if highpass_hz <= 0.0 or sr <= 0 or highpass_hz >= 0.45 * float(sr) or len(x) < 8:
        return np.asarray(x, dtype=np.float64)
    wn = float(highpass_hz) / (0.5 * float(sr))
    sos = butter(2, wn, btype="high", output="sos")
    x64 = np.asarray(x, dtype=np.float64)
    if len(x64) > 15:
        return np.asarray(sosfiltfilt(sos, x64), dtype=np.float64)
    return np.asarray(sosfilt(sos, x64), dtype=np.float64)


def _sub_band_energy_ratio(x: np.ndarray, sr: int, cutoff_hz: float = 85.0) -> float:
    """Fraction of total signal energy residing below cutoff_hz."""
    x64 = np.asarray(x, dtype=np.float64).reshape(-1)
    total_e = float(np.mean(x64 * x64))
    if total_e <= 1e-12 or sr <= 0 or len(x64) < 16:
        return 0.0
    hp = _highpass_filter(x64, sr, cutoff_hz)
    sub = x64 - hp
    sub_e = float(np.mean(sub * sub))
    return float(np.clip(sub_e / max(total_e, 1e-12), 0.0, 1.0))


def _soft_peak_guard(x: np.ndarray, ceiling: float = 0.92, knee: float = 0.84) -> Tuple[np.ndarray, bool]:
    """Smoothly limit peaks to strictly <= ceiling using a tanh soft knee."""
    peak = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
    if peak <= ceiling:
        return x, False

    y = np.array(x, dtype=np.float64, copy=True)
    # If extreme transients exceed 2x ceiling, linearly tame first to avoid heavy saturation
    if peak > 2.0 * ceiling:
        y *= (1.6 * ceiling) / peak

    headroom = max(ceiling - knee, 1e-4)
    mag = np.abs(y)
    over = mag > knee
    if np.any(over):
        y[over] = np.sign(y[over]) * (knee + headroom * np.tanh((mag[over] - knee) / headroom))
    # Guarantee strict ceiling even under float32 rounding
    y = np.clip(y, -ceiling, ceiling)
    return y, True


def normalize_vocal_level(
    audio: np.ndarray,
    sr: int,
    target_rms_db: float = -16.0,
    highpass_hz: float = 85.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Gentle 85 Hz 2nd-order Butterworth high-pass + RMS normalization with soft peak guard <= 0.92.

    Skips processing and returns original audio untouched if near-silent (< -55 dBFS).
    """
    x_in = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x_in) == 0 or sr <= 0:
        return x_in, {
            "applied": False,
            "skipped_reason": "empty_or_invalid",
            "rms_before_db": -120.0,
            "rms_after_db": -120.0,
            "peak_before": 0.0,
            "peak_after": 0.0,
            "gain_db": 0.0,
            "highpass_hz": float(highpass_hz),
            "soft_limited": False,
        }

    rms_before_db = _rms_db(x_in)
    peak_before = float(np.max(np.abs(x_in)))

    if rms_before_db < -55.0:
        return x_in, {
            "applied": False,
            "skipped_reason": "near_silent",
            "rms_before_db": round(rms_before_db, 3),
            "rms_after_db": round(rms_before_db, 3),
            "peak_before": round(peak_before, 5),
            "peak_after": round(peak_before, 5),
            "gain_db": 0.0,
            "highpass_hz": float(highpass_hz),
            "soft_limited": False,
        }

    x_hp = _highpass_filter(x_in, sr, highpass_hz)
    rms_hp = float(np.sqrt(np.mean(x_hp * x_hp) + 1e-18))
    if rms_hp < 1e-6:
        return x_in, {
            "applied": False,
            "skipped_reason": "near_silent_after_highpass",
            "rms_before_db": round(rms_before_db, 3),
            "rms_after_db": round(rms_before_db, 3),
            "peak_before": round(peak_before, 5),
            "peak_after": round(peak_before, 5),
            "gain_db": 0.0,
            "highpass_hz": float(highpass_hz),
            "soft_limited": False,
        }

    target_rms = float(10.0 ** (float(target_rms_db) / 20.0))
    max_gain = float(10.0 ** (30.0 / 20.0))  # Cap boost at +30 dB
    gain = min(target_rms / rms_hp, max_gain)
    y = x_hp * gain
    y, soft_limited = _soft_peak_guard(y, ceiling=0.92, knee=0.84)
    y32 = y.astype(np.float32)

    rms_after_db = _rms_db(y32)
    peak_after = float(np.max(np.abs(y32)))
    gain_db = float(20.0 * np.log10(max(gain, 1e-9)))

    return y32, {
        "applied": True,
        "skipped_reason": None,
        "rms_before_db": round(rms_before_db, 3),
        "rms_after_db": round(rms_after_db, 3),
        "peak_before": round(peak_before, 5),
        "peak_after": round(peak_after, 5),
        "gain_db": round(gain_db, 3),
        "highpass_hz": float(highpass_hz),
        "soft_limited": bool(soft_limited),
    }


def classify_vocal_tessitura(speaker_median_hz: float) -> Dict[str, Any]:
    """Classify vocal tessitura into low (<135 Hz), mid (135-220 Hz), or high (>220 Hz)."""
    hz = float(speaker_median_hz) if np.isfinite(speaker_median_hz) else 0.0
    if hz <= 0.0:
        return {
            "tessitura": "mid",
            "speaker_median_hz": round(hz, 3),
            "lift_scale": 0.85,
            "max_up_st": 5.5,
        }
    if hz < 135.0:
        return {
            "tessitura": "low",
            "speaker_median_hz": round(hz, 3),
            "lift_scale": 1.0,
            "max_up_st": 6.0,
        }
    if hz <= 220.0:
        return {
            "tessitura": "mid",
            "speaker_median_hz": round(hz, 3),
            "lift_scale": 0.85,
            "max_up_st": 5.5,
        }
    return {
        "tessitura": "high",
        "speaker_median_hz": round(hz, 3),
        "lift_scale": 0.60,
        "max_up_st": 4.5,
    }


def _estimate_noise_and_snr(
    audio: np.ndarray,
    sr: int,
    times_s: Optional[np.ndarray] = None,
    f0_hz: Optional[np.ndarray] = None,
    voiced: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Estimate background noise floor (dBFS) and SNR (dB) robustly with or without pauses."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(x) < 64 or sr <= 0:
        return {"noise_floor_db": -120.0, "signal_db": -120.0, "snr_db": 0.0}

    n_fft = 2048 if sr >= 32000 else 1024
    n_fft = min(n_fft, len(x))
    if n_fft < 64:
        return {"noise_floor_db": -120.0, "signal_db": _rms_db(x), "snr_db": 0.0}
    hop = max(16, n_fft // 4)

    freqs, stft_t, Zxx = stft(
        x,
        fs=float(sr),
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        scaling="psd",
    )
    psd = np.abs(Zxx) ** 2  # [F, T]
    df = float(sr) / float(n_fft)
    # One-sided PSD integral over frequency equals frame mean-square power
    frame_pow = np.sum(psd, axis=0) * df
    n_frames = len(frame_pow)
    n_quiet = max(1, int(np.ceil(0.15 * n_frames)))
    quiet_pow = float(np.mean(np.sort(frame_pow)[:n_quiet]))

    # Spectral non-harmonic noise floor on voiced frames (handles continuous singing with no pauses)
    spectral_noise_pow = quiet_pow
    if times_s is not None and f0_hz is not None and voiced is not None and len(times_s) > 0:
        t_f0 = np.asarray(times_s, dtype=np.float64)
        f0 = np.asarray(f0_hz, dtype=np.float64)
        v = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
        if np.any(v):
            idx = np.clip(np.searchsorted(t_f0, stft_t), 0, len(t_f0) - 1)
            prev_idx = np.clip(idx - 1, 0, len(t_f0) - 1)
            use_prev = np.abs(t_f0[prev_idx] - stft_t) < np.abs(t_f0[idx] - stft_t)
            nearest = np.where(use_prev, prev_idx, idx)

            cents_ratio = (2.0 ** (50.0 / 1200.0)) - 1.0
            min_bw = 1.5 * df
            harmonics = np.arange(1, 11, dtype=np.float64)

            nonharm_medians = []
            for j in range(n_frames):
                ni = nearest[j]
                if not v[ni]:
                    continue
                f0_j = float(f0[ni])
                harm_mask = np.zeros(len(freqs), dtype=bool)
                # Exclude DC / sub-80 Hz rumble from noise floor median
                harm_mask |= freqs < 80.0
                for k in harmonics:
                    fk = k * f0_j
                    if fk > 0.5 * sr:
                        break
                    bw = max(fk * cents_ratio, min_bw)
                    harm_mask |= np.abs(freqs - fk) <= bw
                nonharm = psd[~harm_mask, j]
                if len(nonharm) >= 16:
                    # For complex Gaussian noise, |X|^2 is exponential with median = ln(2) * mean
                    nonharm_medians.append(float(np.median(nonharm)) / np.log(2.0))
            if nonharm_medians:
                # Integrate flat equivalent PSD across Nyquist bandwidth
                spectral_noise_pow = float(np.median(nonharm_medians)) * (0.5 * float(sr))

    noise_pow = min(quiet_pow, spectral_noise_pow) if spectral_noise_pow > 0.0 else quiet_pow
    noise_pow = max(noise_pow, 1e-18)

    # Signal power from upper-energy frames (loudest 30%)
    n_sig = max(1, int(np.ceil(0.30 * n_frames)))
    total_sig_pow = float(np.mean(np.sort(frame_pow)[-n_sig:]))
    clean_sig_pow = max(total_sig_pow - noise_pow, 1e-18)

    noise_floor_db = float(10.0 * np.log10(noise_pow))
    signal_db = float(10.0 * np.log10(max(total_sig_pow, 1e-18)))
    snr_db = float(10.0 * np.log10(clean_sig_pow / noise_pow))
    return {
        "noise_floor_db": noise_floor_db,
        "signal_db": signal_db,
        "snr_db": snr_db,
    }


def denoise_harmonic_preserving(
    audio: np.ndarray,
    sr: int,
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """STFT-based Wiener denoiser that protects harmonics 1..10 (+/- 50 cents) on voiced frames.

    Applies a Do-No-Harm check: returns denoised audio only if estimated SNR improves >= +1.5 dB
    and voiced_ratio stays >= 0.85 * original.
    """
    x_in = np.asarray(audio, dtype=np.float32).reshape(-1)
    t_f0 = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
    voiced_ratio_before = float(np.mean(v)) if len(v) > 0 else 0.0

    before_stats = _estimate_noise_and_snr(x_in, sr, t_f0, f0, v)
    snr_before_db = before_stats["snr_db"]
    noise_before_db = before_stats["noise_floor_db"]

    if len(x_in) < 256 or sr <= 0:
        return x_in, {
            "applied": False,
            "reason": "too_short",
            "snr_before_db": round(snr_before_db, 3),
            "snr_after_db": round(snr_before_db, 3),
            "snr_gain_db": 0.0,
            "noise_floor_before_db": round(noise_before_db, 3),
            "noise_floor_after_db": round(noise_before_db, 3),
            "voiced_ratio_before": round(voiced_ratio_before, 4),
            "voiced_ratio_after": round(voiced_ratio_before, 4),
        }

    n_fft = 2048 if sr >= 32000 else 1024
    n_fft = min(n_fft, len(x_in))
    hop = max(32, n_fft // 4)

    x64 = x_in.astype(np.float64)
    freqs, stft_t, Zxx = stft(
        x64,
        fs=float(sr),
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )
    P = np.abs(Zxx) ** 2  # [F, T]
    n_freqs, n_frames = P.shape

    # Estimate stationary noise PSD from quietest 15% of frames
    frame_energy = np.mean(P, axis=0)
    n_quiet = max(1, int(np.ceil(0.15 * n_frames)))
    quiet_idx = np.argsort(frame_energy)[:n_quiet]
    noise_psd = np.mean(P[:, quiet_idx], axis=1, keepdims=True)

    # Wiener gain with gentle floor to prevent musical noise
    gain_floor = 0.08
    gain = np.maximum(P - noise_psd, 0.0) / (P + 1e-12)
    gain = np.clip(gain, gain_floor, 1.0)

    # Light temporal smoothing (3-frame moving average) to reduce musical noise
    if n_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        gain_sm = np.empty_like(gain)
        for fi in range(n_freqs):
            gain_sm[fi] = np.convolve(gain[fi], kernel, mode="same")
        gain = np.clip(gain_sm, gain_floor, 1.0)

    # Protect harmonics 1..10 (+/- 50 cents) on voiced frames
    if len(t_f0) > 0 and np.any(v):
        idx = np.clip(np.searchsorted(t_f0, stft_t), 0, len(t_f0) - 1)
        prev_idx = np.clip(idx - 1, 0, len(t_f0) - 1)
        use_prev = np.abs(t_f0[prev_idx] - stft_t) < np.abs(t_f0[idx] - stft_t)
        nearest = np.where(use_prev, prev_idx, idx)

        cents_ratio = (2.0 ** (50.0 / 1200.0)) - 1.0
        min_bw = 1.25 * (float(sr) / float(n_fft))
        harmonics = np.arange(1, 11, dtype=np.float64)

        for j in range(n_frames):
            ni = nearest[j]
            if not v[ni]:
                continue
            f0_j = float(f0[ni])
            for k in harmonics:
                fk = k * f0_j
                if fk > 0.5 * float(sr):
                    break
                bw = max(fk * cents_ratio, min_bw)
                mask = np.abs(freqs - fk) <= bw
                gain[mask, j] = 1.0

    _, y64 = istft(
        Zxx * gain,
        fs=float(sr),
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )
    if len(y64) >= len(x_in):
        y64 = y64[: len(x_in)]
    else:
        y64 = np.pad(y64, (0, len(x_in) - len(y64)))
    y32 = np.asarray(y64, dtype=np.float32)

    # Do-No-Harm check: SNR must improve >= +1.5 dB AND voiced_ratio >= 0.85 * original
    t_a, f0_a, v_a, _ = extract_f0_independent(y32, sr)
    v_a_clean = np.asarray(v_a, dtype=bool) & np.isfinite(f0_a) & (np.asarray(f0_a) > 0.0)
    voiced_ratio_after = float(np.mean(v_a_clean)) if len(v_a_clean) > 0 else 0.0

    after_stats = _estimate_noise_and_snr(y32, sr, t_a, f0_a, v_a_clean)
    snr_after_db = after_stats["snr_db"]
    noise_after_db = after_stats["noise_floor_db"]
    snr_gain_db = float(snr_after_db - snr_before_db)

    snr_ok = snr_gain_db >= 1.5
    voiced_ok = voiced_ratio_after >= 0.85 * voiced_ratio_before

    if snr_ok and voiced_ok:
        return y32, {
            "applied": True,
            "reason": "accepted",
            "snr_before_db": round(snr_before_db, 3),
            "snr_after_db": round(snr_after_db, 3),
            "snr_gain_db": round(snr_gain_db, 3),
            "noise_floor_before_db": round(noise_before_db, 3),
            "noise_floor_after_db": round(noise_after_db, 3),
            "voiced_ratio_before": round(voiced_ratio_before, 4),
            "voiced_ratio_after": round(voiced_ratio_after, 4),
        }

    reason = "snr_gain_insufficient" if not snr_ok else "voiced_ratio_dropped"
    return x_in, {
        "applied": False,
        "reason": f"do_no_harm_rollback:{reason}",
        "snr_before_db": round(snr_before_db, 3),
        "snr_after_db": round(snr_before_db, 3),
        "candidate_snr_after_db": round(snr_after_db, 3),
        "snr_gain_db": 0.0,
        "candidate_snr_gain_db": round(snr_gain_db, 3),
        "noise_floor_before_db": round(noise_before_db, 3),
        "noise_floor_after_db": round(noise_before_db, 3),
        "voiced_ratio_before": round(voiced_ratio_before, 4),
        "voiced_ratio_after": round(voiced_ratio_before, 4),
        "candidate_voiced_ratio_after": round(voiced_ratio_after, 4),
    }


def _get_hdemucs_model() -> Tuple[Any, int, int]:
    """Lazy-load and cache torchaudio HDEMUCS_HIGH_MUSDB_PLUS on CPU."""
    global _HDEMUCS_MODEL, _HDEMUCS_SAMPLE_RATE, _HDEMUCS_VOCALS_INDEX
    if _HDEMUCS_MODEL is None:
        import torchaudio

        bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
        model = bundle.get_model().to("cpu")
        model.eval()
        sr_model = int(getattr(bundle, "sample_rate", 44100))
        sources = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
        vocals_idx = sources.index("vocals") if "vocals" in sources else len(sources) - 1
        _HDEMUCS_MODEL = model
        _HDEMUCS_SAMPLE_RATE = sr_model
        _HDEMUCS_VOCALS_INDEX = vocals_idx
    return _HDEMUCS_MODEL, _HDEMUCS_SAMPLE_RATE, _HDEMUCS_VOCALS_INDEX


def isolate_vocals_hdemucs(
    audio: np.ndarray,
    sr: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Isolate vocals using lazy-loaded torchaudio HDEMUCS_HIGH_MUSDB_PLUS on CPU.

    Resamples mono -> stereo 44100 Hz, extracts the 'vocals' stem, and converts back
    to mono at original sr. Any runtime/loading error safely returns original audio with a warning.
    """
    x_in = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x_in) == 0 or sr <= 0:
        return x_in, {"applied": False, "warning": "empty_or_invalid_audio"}

    try:
        import torch
        import torchaudio.functional as TAF

        model, model_sr, vocals_idx = _get_hdemucs_model()

        wav_mono = torch.from_numpy(x_in.copy()).unsqueeze(0)  # [1, T]
        if int(sr) != model_sr:
            wav_mono = TAF.resample(wav_mono, orig_freq=int(sr), new_freq=model_sr)
        wav_stereo = wav_mono.repeat(2, 1)  # [2, T_44k]

        ref = wav_stereo.mean(dim=0)
        ref_mean = ref.mean()
        ref_std = ref.std()
        if float(ref_std) < 1e-8:
            return x_in, {"applied": False, "warning": "near_constant_signal"}
        wav_norm = (wav_stereo - ref_mean) / (ref_std + 1e-8)

        n_samples = wav_norm.shape[-1]
        chunk_len = int(10 * model_sr)
        overlap = int(1 * model_sr)

        with torch.no_grad():
            if n_samples <= chunk_len:
                est = model(wav_norm.unsqueeze(0))[0, vocals_idx]  # [2, T_44k]
            else:
                step = max(1, chunk_len - overlap)
                est = torch.zeros_like(wav_norm)
                weight = torch.zeros(n_samples, dtype=wav_norm.dtype)
                pos = 0
                while pos < n_samples:
                    end = min(pos + chunk_len, n_samples)
                    chunk = wav_norm[:, pos:end]
                    out_chunk = model(chunk.unsqueeze(0))[0, vocals_idx]
                    c_len = end - pos
                    w = torch.hann_window(c_len, periodic=False, dtype=wav_norm.dtype).clamp(min=1e-3)
                    est[:, pos:end] += out_chunk * w.unsqueeze(0)
                    weight[pos:end] += w
                    if end >= n_samples:
                        break
                    pos += step
                est = est / weight.clamp(min=1e-6).unsqueeze(0)

        vocals_stereo = est * (ref_std + 1e-8) + ref_mean
        vocals_mono = vocals_stereo.mean(dim=0, keepdim=True)  # [1, T_44k]
        if int(sr) != model_sr:
            vocals_mono = TAF.resample(vocals_mono, orig_freq=model_sr, new_freq=int(sr))

        out_np = vocals_mono.squeeze(0).cpu().numpy().astype(np.float32)
        if len(out_np) >= len(x_in):
            out_np = out_np[: len(x_in)]
        else:
            out_np = np.pad(out_np, (0, len(x_in) - len(out_np)))

        return out_np, {
            "applied": True,
            "model": "HDEMUCS_HIGH_MUSDB_PLUS",
            "model_sample_rate": model_sr,
            "vocals_stem_index": vocals_idx,
            "warning": None,
        }
    except Exception as exc:
        msg = f"HDemucs vocal isolation failed; returning original audio: {exc}"
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return x_in, {
            "applied": False,
            "model": "HDEMUCS_HIGH_MUSDB_PLUS",
            "warning": msg,
        }


def preprocess_universal_vocal(
    audio: np.ndarray,
    sr: int,
    enable_hdemucs: bool = True,
    enable_denoise: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Universal any-background pre-conditioning with strict Do-No-Harm guarantees.

    Steps:
    1) Conditional level normalization + 85 Hz HPF (only if RMS < -24 dBFS or sub-85 Hz rumble >= 5%).
    2) Initial F0 extraction + polyphony bleed estimation.
    3) Conditional HDemucs vocal isolation if bleed >= 0.35 (kept only if bleed drops >= 0.08
       and voiced_ratio >= 0.65 * original).
    4) Conditional harmonic-preserving Wiener denoise if noise floor > -42 dBFS (kept only if
       SNR improves >= +1.5 dB and voiced_ratio >= 0.85 * original).
    If no cleanup is applied, returns exact original audio untouched (0.0 sample diff).
    """
    orig_audio = np.asarray(audio, dtype=np.float32)
    x_orig = orig_audio.reshape(-1)
    if len(x_orig) == 0 or sr <= 0:
        return orig_audio, {
            "applied_hdemucs": False,
            "applied_denoise": False,
            "applied_level_norm": False,
            "bleed_before": 0.0,
            "bleed_after": 0.0,
            "snr_before_db": 0.0,
            "snr_after_db": 0.0,
            "noise_floor_before_db": -120.0,
            "noise_floor_after_db": -120.0,
        }

    # Initial diagnostics on original audio
    rms_init_db = _rms_db(x_orig)
    sub_rumble_ratio = _sub_band_energy_ratio(x_orig, sr, cutoff_hz=85.0)
    needs_level_norm = (rms_init_db >= -55.0) and (rms_init_db < -24.0 or sub_rumble_ratio >= 0.05)

    cur_audio = x_orig
    applied_level_norm = False
    level_report: Dict[str, Any] = {"applied": False}
    if needs_level_norm:
        norm_audio, level_report = normalize_vocal_level(cur_audio, sr)
        if level_report.get("applied", False):
            cur_audio = norm_audio
            applied_level_norm = True

    times_s, f0_hz, voiced, _ = extract_f0_independent(cur_audio, sr)
    v_cur = np.asarray(voiced, dtype=bool) & np.isfinite(f0_hz) & (np.asarray(f0_hz) > 0.0)
    voiced_ratio_init = float(np.mean(v_cur)) if len(v_cur) > 0 else 0.0

    bleed_before = float(estimate_polyphony_bleed(cur_audio, sr, times_s, f0_hz, v_cur))
    bleed_after = bleed_before

    init_snr_stats = _estimate_noise_and_snr(cur_audio, sr, times_s, f0_hz, v_cur)
    snr_before_db = float(init_snr_stats["snr_db"])
    snr_after_db = snr_before_db
    noise_before_db = float(init_snr_stats["noise_floor_db"])
    noise_after_db = noise_before_db

    # Step 2: Conditional HDemucs vocal isolation for backing-track bleed
    applied_hdemucs = False
    hdemucs_report: Dict[str, Any] = {"applied": False}
    if enable_hdemucs and bleed_before >= 0.35:
        sep_audio, hdemucs_report = isolate_vocals_hdemucs(cur_audio, sr)
        if hdemucs_report.get("applied", False):
            t_sep, f0_sep, v_sep, _ = extract_f0_independent(sep_audio, sr)
            v_sep_clean = np.asarray(v_sep, dtype=bool) & np.isfinite(f0_sep) & (np.asarray(f0_sep) > 0.0)
            voiced_ratio_sep = float(np.mean(v_sep_clean)) if len(v_sep_clean) > 0 else 0.0
            bleed_sep = float(estimate_polyphony_bleed(sep_audio, sr, t_sep, f0_sep, v_sep_clean))

            bleed_improved = (bleed_before - bleed_sep) >= 0.08
            voiced_ok = voiced_ratio_sep >= 0.65 * voiced_ratio_init
            if bleed_improved and voiced_ok:
                cur_audio = sep_audio
                times_s, f0_hz, v_cur = t_sep, f0_sep, v_sep_clean
                bleed_after = bleed_sep
                applied_hdemucs = True
                post_sep_stats = _estimate_noise_and_snr(cur_audio, sr, times_s, f0_hz, v_cur)
                snr_after_db = float(post_sep_stats["snr_db"])
                noise_after_db = float(post_sep_stats["noise_floor_db"])
            else:
                hdemucs_report["applied"] = False
                hdemucs_report["rollback_reason"] = (
                    "bleed_drop_insufficient" if not bleed_improved else "voiced_ratio_dropped"
                )
                hdemucs_report["candidate_bleed_after"] = round(bleed_sep, 4)
                hdemucs_report["candidate_voiced_ratio"] = round(voiced_ratio_sep, 4)

    # Step 3: Conditional harmonic-preserving Wiener denoising for noisy rooms
    applied_denoise = False
    denoise_report: Dict[str, Any] = {"applied": False}
    cur_noise_db = noise_after_db if applied_hdemucs else noise_before_db
    if enable_denoise and cur_noise_db > -42.0:
        den_audio, denoise_report = denoise_harmonic_preserving(cur_audio, sr, times_s, f0_hz, v_cur)
        if denoise_report.get("applied", False):
            cur_audio = den_audio
            applied_denoise = True
            t_d, f0_d, v_d, _ = extract_f0_independent(cur_audio, sr)
            v_d_clean = np.asarray(v_d, dtype=bool) & np.isfinite(f0_d) & (np.asarray(f0_d) > 0.0)
            bleed_after = float(estimate_polyphony_bleed(cur_audio, sr, t_d, f0_d, v_d_clean))
            post_den_stats = _estimate_noise_and_snr(cur_audio, sr, t_d, f0_d, v_d_clean)
            snr_after_db = float(post_den_stats["snr_db"])
            noise_after_db = float(post_den_stats["noise_floor_db"])

    any_applied = applied_level_norm or applied_hdemucs or applied_denoise
    out_audio = cur_audio if any_applied else orig_audio

    report: Dict[str, Any] = {
        "applied_hdemucs": bool(applied_hdemucs),
        "applied_denoise": bool(applied_denoise),
        "applied_level_norm": bool(applied_level_norm),
        "bleed_before": round(bleed_before, 4),
        "bleed_after": round(bleed_after, 4),
        "snr_before_db": round(snr_before_db, 3),
        "snr_after_db": round(snr_after_db, 3),
        "noise_floor_before_db": round(noise_before_db, 3),
        "noise_floor_after_db": round(noise_after_db, 3),
        "rms_before_db": round(rms_init_db, 3),
        "sub_85hz_energy_ratio": round(sub_rumble_ratio, 4),
        "level_norm_report": level_report,
        "hdemucs_report": hdemucs_report,
        "denoise_report": denoise_report,
    }
    return out_audio, report
