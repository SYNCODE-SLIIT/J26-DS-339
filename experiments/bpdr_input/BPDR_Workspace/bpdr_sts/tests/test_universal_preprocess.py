"""Unit tests for BPDR-STS v3 universal pre-conditioning and vowel-core refinement."""

import unittest
from unittest.mock import patch
import warnings

import numpy as np

from bpdr_sts.decomposition import (
    extract_disentangled_prosody,
    extract_f0_independent,
    refine_vowel_core_bounds,
)
from bpdr_sts.preprocess import (
    classify_vocal_tessitura,
    denoise_harmonic_preserving,
    isolate_vocals_hdemucs,
    normalize_vocal_level,
    preprocess_universal_vocal,
)


def _synth_harmonic_vocal(
    sr: int = 16000,
    duration_s: float = 1.6,
    f0_hz: float = 200.0,
    amplitude: float = 0.22,
) -> np.ndarray:
    """Synthesize a clean multi-harmonic voiced vocal waveform with gentle pauses."""
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.zeros(n, dtype=np.float64)
    for k, amp in ((1, 1.0), (2, 0.65), (3, 0.45), (4, 0.28), (5, 0.16), (6, 0.08)):
        sig += amp * np.sin(2.0 * np.pi * (k * f0_hz) * t)
    sig = sig / max(np.max(np.abs(sig)), 1e-9)

    # Create two voiced phrases with a clean silence gap in the middle
    env = np.zeros(n, dtype=np.float64)
    for s0, s1 in ((0.15, 0.75), (0.95, 1.45)):
        i0 = min(n, int(round(s0 * sr)))
        i1 = min(n, int(round(s1 * sr)))
        if i1 - i0 < 4:
            continue
        ramp = min(int(round(0.02 * sr)), (i1 - i0) // 2)
        env[i0:i1] = 1.0
        env[i0 : i0 + ramp] = np.linspace(0.0, 1.0, ramp)
        env[i1 - ramp : i1] = np.linspace(1.0, 0.0, ramp)

    y = (amplitude * sig * env).astype(np.float32)
    return y


class TestUniversalPreprocess(unittest.TestCase):
    def test_normalize_vocal_level_boost_and_highpass(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float64) / float(sr)
        # Quiet 220 Hz vocal + strong 35 Hz rumble
        vocal = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
        rumble = 0.04 * np.sin(2.0 * np.pi * 35.0 * t)
        x = (vocal + rumble).astype(np.float32)

        y, rep = normalize_vocal_level(x, sr, target_rms_db=-16.0, highpass_hz=85.0)
        self.assertTrue(rep["applied"])
        self.assertAlmostEqual(rep["rms_after_db"], -16.0, delta=1.0)
        self.assertLessEqual(float(np.max(np.abs(y))), 0.92 + 1e-6)

        # Verify 35 Hz rumble is strongly suppressed relative to 220 Hz vocal
        freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
        spec_y = np.abs(np.fft.rfft(y))
        mag_35 = float(spec_y[np.argmin(np.abs(freqs - 35.0))])
        mag_220 = float(spec_y[np.argmin(np.abs(freqs - 220.0))])
        self.assertLess(mag_35 / max(mag_220, 1e-9), 0.35)

    def test_normalize_vocal_level_soft_peak_guard_and_near_silent_skip(self) -> None:
        sr = 16000
        # Near-silent (< -55 dBFS) must be skipped untouched
        quiet = np.full(sr // 2, 1e-4, dtype=np.float32)
        y_q, rep_q = normalize_vocal_level(quiet, sr)
        self.assertFalse(rep_q["applied"])
        self.assertEqual(rep_q["skipped_reason"], "near_silent")
        self.assertEqual(float(np.max(np.abs(y_q - quiet))), 0.0)

        # High crest factor signal (sharp transient spikes) must stay <= 0.92
        t = np.arange(sr, dtype=np.float64) / float(sr)
        spiky = (0.05 * np.sin(2.0 * np.pi * 250.0 * t)).astype(np.float32)
        spiky[sr // 4] = 0.95
        spiky[sr // 2] = -0.95
        y_s, rep_s = normalize_vocal_level(spiky, sr, target_rms_db=-16.0)
        self.assertTrue(rep_s["applied"])
        self.assertTrue(rep_s["soft_limited"])
        self.assertLessEqual(float(np.max(np.abs(y_s))), 0.92 + 1e-6)

    def test_classify_vocal_tessitura(self) -> None:
        low = classify_vocal_tessitura(110.0)
        self.assertEqual(low["tessitura"], "low")
        self.assertEqual(low["lift_scale"], 1.0)
        self.assertEqual(low["max_up_st"], 6.0)

        mid_lo = classify_vocal_tessitura(135.0)
        mid_hi = classify_vocal_tessitura(220.0)
        for mid in (mid_lo, mid_hi):
            self.assertEqual(mid["tessitura"], "mid")
            self.assertEqual(mid["lift_scale"], 0.85)
            self.assertEqual(mid["max_up_st"], 5.5)

        high = classify_vocal_tessitura(260.0)
        self.assertEqual(high["tessitura"], "high")
        self.assertEqual(high["lift_scale"], 0.60)
        self.assertEqual(high["max_up_st"], 4.5)

    def test_denoise_harmonic_preserving_improves_snr_and_preserves_voicing(self) -> None:
        sr = 16000
        rng = np.random.default_rng(42)
        clean = _synth_harmonic_vocal(sr=sr, duration_s=1.6, f0_hz=210.0, amplitude=0.30)
        noise = (0.045 * rng.standard_normal(len(clean))).astype(np.float32)
        noisy = clean + noise

        times_s, f0_hz, voiced, _ = extract_f0_independent(noisy, sr)
        v_orig = np.asarray(voiced, dtype=bool) & np.isfinite(f0_hz) & (f0_hz > 0.0)
        orig_vr = float(np.mean(v_orig))
        self.assertGreater(orig_vr, 0.30)

        denoised, rep = denoise_harmonic_preserving(noisy, sr, times_s, f0_hz, voiced)
        self.assertTrue(rep["applied"], msg=f"Expected denoise to be applied, got report: {rep}")
        self.assertGreaterEqual(rep["snr_after_db"] - rep["snr_before_db"], 1.5)
        self.assertGreaterEqual(rep["voiced_ratio_after"], 0.85 * rep["voiced_ratio_before"])

        # True ground-truth SNR vs clean reference must also improve
        err_before = float(np.mean((noisy - clean) ** 2))
        err_after = float(np.mean((denoised - clean) ** 2))
        self.assertLess(err_after, err_before * 0.65)

    def test_refine_vowel_core_bounds_excludes_consonant_bursts(self) -> None:
        sr = 16000
        rng = np.random.default_rng(7)
        dur_s = 0.44
        n = int(round(sr * dur_s))
        t = np.arange(n, dtype=np.float64) / float(sr)

        # [0.00, 0.10]: high-frequency consonant noise burst (/s/ or /t/)
        # [0.10, 0.34]: steady harmonic vowel at 180 Hz
        # [0.34, 0.44]: trailing high-frequency consonant burst
        x = np.zeros(n, dtype=np.float64)
        i_v0 = int(round(0.10 * sr))
        i_v1 = int(round(0.34 * sr))

        # High-ZCR consonant bursts (differenced white noise emphasizes high frequencies)
        raw_n1 = rng.standard_normal(i_v0 + 1)
        x[:i_v0] = 0.25 * np.diff(raw_n1)
        raw_n2 = rng.standard_normal(n - i_v1 + 1)
        x[i_v1:] = 0.25 * np.diff(raw_n2)

        tv = t[i_v0:i_v1]
        vowel = (
            0.35 * np.sin(2.0 * np.pi * 180.0 * tv)
            + 0.20 * np.sin(2.0 * np.pi * 360.0 * tv)
            + 0.10 * np.sin(2.0 * np.pi * 540.0 * tv)
        )
        x[i_v0:i_v1] = vowel
        x32 = x.astype(np.float32)

        # Even if voiced flag is smeared across the whole syllable, ZCR + spectral flux must trim edges
        f0_times = np.arange(0.0, dur_s, 0.01)
        f0_vals = np.full_like(f0_times, 180.0)
        voiced_all = np.ones_like(f0_times, dtype=bool)

        v_start, v_end = refine_vowel_core_bounds(
            x32, sr, onset_s=0.0, offset_s=dur_s, times_s=f0_times, f0_hz=f0_vals, voiced=voiced_all
        )
        self.assertGreaterEqual(v_start, 0.095, msg=f"Leading consonant not trimmed: v_start={v_start}")
        self.assertLessEqual(v_end, 0.345, msg=f"Trailing consonant not trimmed: v_end={v_end}")
        self.assertGreaterEqual(v_end - v_start, 0.025)

        # Short span fallback must stay valid and within [onset_s, offset_s]
        s0, s1 = refine_vowel_core_bounds(
            x32, sr, onset_s=0.15, offset_s=0.18, times_s=f0_times, f0_hz=f0_vals, voiced=voiced_all
        )
        self.assertGreaterEqual(s0, 0.15)
        self.assertLessEqual(s1, 0.18)
        self.assertGreaterEqual(s1 - s0, 0.0249)

        # Verify integration in extract_disentangled_prosody
        prosody = extract_disentangled_prosody(x32, sr, f0_times, f0_vals, voiced_all)
        self.assertGreaterEqual(len(prosody["spans"]), 1)
        sp = prosody["spans"][0]
        self.assertGreaterEqual(sp.vowel_core_start_s, 0.095)
        self.assertLessEqual(sp.vowel_core_end_s, 0.345)

    def test_preprocess_universal_vocal_clean_passthrough(self) -> None:
        sr = 16000
        # Clean harmonic vocal already at healthy level (~ -15 dBFS), no bleed, no noise
        clean = _synth_harmonic_vocal(sr=sr, duration_s=1.6, f0_hz=200.0, amplitude=0.32)

        out, rep = preprocess_universal_vocal(clean, sr, enable_hdemucs=True, enable_denoise=True)
        self.assertFalse(rep["applied_level_norm"], msg=f"Unexpected level norm: {rep}")
        self.assertFalse(rep["applied_hdemucs"], msg=f"Unexpected hdemucs: {rep}")
        self.assertFalse(rep["applied_denoise"], msg=f"Unexpected denoise: {rep}")
        self.assertEqual(float(np.max(np.abs(out - clean))), 0.0)
        for key in (
            "applied_hdemucs",
            "applied_denoise",
            "applied_level_norm",
            "bleed_before",
            "bleed_after",
            "snr_before_db",
            "snr_after_db",
        ):
            self.assertIn(key, rep)

    def test_preprocess_universal_vocal_noisy_triggers_denoise(self) -> None:
        sr = 16000
        rng = np.random.default_rng(123)
        clean = _synth_harmonic_vocal(sr=sr, duration_s=1.6, f0_hz=200.0, amplitude=0.32)
        noisy = clean + (0.04 * rng.standard_normal(len(clean))).astype(np.float32)

        out, rep = preprocess_universal_vocal(noisy, sr, enable_hdemucs=False, enable_denoise=True)
        self.assertTrue(rep["applied_denoise"], msg=f"Expected denoise on noisy vocal: {rep}")
        self.assertGreater(rep["snr_after_db"], rep["snr_before_db"])
        self.assertEqual(len(out), len(noisy))

    def test_isolate_vocals_hdemucs_error_returns_original_with_warning(self) -> None:
        sr = 16000
        x = _synth_harmonic_vocal(sr=sr, duration_s=1.0, f0_hz=200.0, amplitude=0.25)
        with patch("bpdr_sts.preprocess._get_hdemucs_model", side_effect=RuntimeError("mock offline")):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out, rep = isolate_vocals_hdemucs(x, sr)
        self.assertFalse(rep["applied"])
        self.assertIn("mock offline", rep["warning"])
        self.assertEqual(float(np.max(np.abs(out - x))), 0.0)
        self.assertTrue(len(caught) >= 1)


if __name__ == "__main__":
    unittest.main()
