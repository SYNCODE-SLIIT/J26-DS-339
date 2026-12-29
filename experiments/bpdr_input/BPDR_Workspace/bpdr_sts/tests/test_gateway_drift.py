"""Unit and integration tests for Adaptive Vocal Gateway (Mode 1/2/3, drift repair, bleed, harmonizability)."""

import json
import unittest
from unittest.mock import patch
import numpy as np

from bpdr_sts.contracts import GateDecision, VocalMode
from bpdr_sts.decomposition import extract_f0_independent
from bpdr_sts.drift_repair import unwarp_global_pitch_drift
from bpdr_sts.gate import (
    classify_vocal_input,
    compute_harmonizability_score,
    estimate_global_pitch_drift,
    estimate_polyphony_bleed,
)
from bpdr_sts.vocoder import available_backends


def _make_harmonic_singing_phrase(
    sr: int = 16000,
    notes_hz=(220.0, 246.9417, 261.6256, 293.6648, 329.6276, 293.6648, 261.6256, 220.0),
    note_dur: float = 0.65,
    gap_dur: float = 0.05,
    total_drift_cents: float = 0.0,
    n_harmonics: int = 5,
    vibrato_cents: float = 0.0,
) -> np.ndarray:
    """Synthesize a solo harmonic singing phrase with optional linear global pitch drift."""
    step_s = note_dur + gap_dur
    total_dur = len(notes_hz) * step_s
    n_total = int(round(total_dur * sr))
    t_all = np.arange(n_total, dtype=np.float64) / float(sr)

    f_inst = np.zeros(n_total, dtype=np.float64)
    env = np.zeros(n_total, dtype=np.float64)

    for idx, f_note in enumerate(notes_hz):
        i0 = int(round(idx * step_s * sr))
        n_note = int(round(note_dur * sr))
        i1 = min(n_total, i0 + n_note)
        if i1 <= i0:
            continue
        t_local = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        t_global = t_all[i0:i1]
        drift_c = total_drift_cents * (t_global / max(total_dur, 1e-6))
        vib_c = vibrato_cents * np.sin(2.0 * np.pi * 5.5 * t_local) if vibrato_cents > 0.0 else 0.0
        f_inst[i0:i1] = f_note * (2.0 ** ((drift_c + vib_c) / 1200.0))
        fade = np.minimum(1.0, t_local / 0.03) * np.minimum(1.0, (note_dur - t_local) / 0.03)
        env[i0:i1] = np.clip(fade, 0.0, 1.0)

    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    sig = np.zeros(n_total, dtype=np.float64)
    for k in range(1, n_harmonics + 1):
        sig += (1.0 / (k ** 1.4)) * np.sin(k * phase)
    peak = float(np.max(np.abs(sig))) if len(sig) else 1.0
    sig = 0.40 * env * (sig / max(peak, 1e-9))
    return sig.astype(np.float32)


def _make_gliding_speech_like(sr: int = 16000) -> np.ndarray:
    """Synthesize rapid continuous pitch glides mimicking speech prosody."""
    chunks = []
    syll_specs = [
        (180.0, 115.0, 0.22),
        (135.0, 215.0, 0.24),
        (205.0, 125.0, 0.22),
        (145.0, 235.0, 0.25),
        (215.0, 115.0, 0.26),
        (140.0, 205.0, 0.22),
    ]
    for f0_a, f0_b, dur in syll_specs:
        t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
        f_inst = np.linspace(f0_a, f0_b, len(t))
        phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
        env = np.sin(np.pi * t / dur)
        chunks.append((0.35 * env * np.sin(phase)).astype(np.float32))
        chunks.append(np.zeros(int(sr * 0.12), dtype=np.float32))
    return np.concatenate(chunks)


class TestAdaptiveVocalGatewayAndDrift(unittest.TestCase):
    def test_gate_decision_defaults_and_json_serialization(self):
        d = GateDecision(
            mode=VocalMode.AMATEUR_DRIFTING_SINGING,
            reason="drift detected",
            plateau_fraction=0.72,
            voiced_ratio=0.80,
            clipped_fraction=0.0,
            rms_db=-18.0,
            duration_s=5.0,
        )
        as_dict = d.to_dict()
        self.assertEqual(as_dict["mode"], "AMATEUR_DRIFTING_SINGING")
        self.assertEqual(as_dict["harmonizability_score"], 0.0)
        self.assertEqual(as_dict["global_drift_cents"], 0.0)
        self.assertEqual(as_dict["polyphony_bleed_risk"], 0.0)
        self.assertFalse(as_dict["polyphony_warning"])
        self.assertEqual(as_dict["advisories"], [])
        # Must be cleanly JSON-serializable
        encoded = json.dumps(as_dict)
        self.assertIn("AMATEUR_DRIFTING_SINGING", encoded)

    def test_mode_1_2_3_and_reject_routing(self):
        sr = 16000

        # Mode 0: REJECT (silence)
        silent = np.zeros(sr * 2, dtype=np.float32)
        t0 = np.arange(0.0, 2.0, 0.01)
        d_rej = classify_vocal_input(silent, sr, t0, np.full_like(t0, 220.0), np.ones_like(t0, dtype=bool))
        self.assertEqual(d_rej.mode, VocalMode.REJECT)
        self.assertEqual(d_rej.harmonizability_score, 0.0)

        # Mode 1: CLEAN_SINGING (stable pitch plateaus, ~0 c drift)
        clean = _make_harmonic_singing_phrase(sr=sr, total_drift_cents=0.0, vibrato_cents=15.0)
        t_c, f0_c, v_c, _ = extract_f0_independent(clean, sr)
        d_clean = classify_vocal_input(clean, sr, t_c, f0_c, v_c)
        self.assertEqual(d_clean.mode, VocalMode.CLEAN_SINGING)
        self.assertGreaterEqual(d_clean.plateau_fraction, 0.209)
        self.assertLess(abs(d_clean.global_drift_cents), 65.0)
        self.assertFalse(d_clean.polyphony_warning)
        self.assertGreater(d_clean.harmonizability_score, 75.0)

        # Mode 2: AMATEUR_DRIFTING_SINGING (steady plateaus + +120 c linear drift)
        drifting = _make_harmonic_singing_phrase(sr=sr, total_drift_cents=120.0)
        t_d, f0_d, v_d, _ = extract_f0_independent(drifting, sr)
        d_drift = classify_vocal_input(drifting, sr, t_d, f0_d, v_d)
        self.assertEqual(d_drift.mode, VocalMode.AMATEUR_DRIFTING_SINGING)
        self.assertGreaterEqual(d_drift.plateau_fraction, 0.209)
        self.assertGreaterEqual(abs(d_drift.global_drift_cents), 65.0)
        self.assertGreater(d_drift.global_drift_cents, 80.0)

        # Mode 3: SPEECH_OR_SPEAK_SINGING (gliding contours, low plateau fraction)
        speech = _make_gliding_speech_like(sr=sr)
        t_s, f0_s, v_s, _ = extract_f0_independent(speech, sr)
        d_speech = classify_vocal_input(speech, sr, t_s, f0_s, v_s)
        self.assertEqual(d_speech.mode, VocalMode.SPEECH_OR_SPEAK_SINGING)
        self.assertLess(d_speech.plateau_fraction, 0.209)

    def test_synthetic_plus_and_minus_120c_drift_detection(self):
        sr = 16000
        for target_drift in (120.0, -120.0):
            sig = _make_harmonic_singing_phrase(sr=sr, total_drift_cents=target_drift)
            t, f0, v, _ = extract_f0_independent(sig, sr)
            est = estimate_global_pitch_drift(t, f0, v)
            self.assertAlmostEqual(est, target_drift, delta=25.0)

    @unittest.skipUnless(available_backends()["parselmouth"], "parselmouth not installed")
    def test_unwarp_global_pitch_drift_recovers_plus_and_minus_120c(self):
        sr = 16000
        for target_drift in (120.0, -120.0):
            sig = _make_harmonic_singing_phrase(sr=sr, total_drift_cents=target_drift, vibrato_cents=12.0)
            t, f0, v, _ = extract_f0_independent(sig, sr)
            repaired, rep = unwarp_global_pitch_drift(sig, sr, t, f0, v, max_correction_cents=250.0)
            self.assertTrue(np.isfinite(repaired).all())
            self.assertTrue(rep["applied"], f"Expected repair to apply for {target_drift}c drift: {rep}")
            self.assertFalse(rep["rolled_back"])
            self.assertLess(abs(rep["drift_after_cents"]), 30.0)
            # Re-verify independently via classify_vocal_input -> now Mode 1 CLEAN_SINGING
            t_r, f0_r, v_r, _ = extract_f0_independent(repaired, sr)
            d_after = classify_vocal_input(repaired, sr, t_r, f0_r, v_r)
            self.assertEqual(d_after.mode, VocalMode.CLEAN_SINGING)
            self.assertLess(abs(d_after.global_drift_cents), 30.0)

    @unittest.skipUnless(available_backends()["parselmouth"], "parselmouth not installed")
    def test_unwarp_rolls_back_when_drift_does_not_improve(self):
        sr = 16000
        sig = _make_harmonic_singing_phrase(sr=sr, total_drift_cents=120.0)
        t, f0, v, _ = extract_f0_independent(sig, sr)
        # Simulate a case where post-repair drift fails to drop below 0.85 * |drift_before|
        with patch("bpdr_sts.drift_repair.estimate_global_pitch_drift", side_effect=[120.0, 115.0]):
            out, rep = unwarp_global_pitch_drift(sig, sr, t, f0, v)
        self.assertFalse(rep["applied"])
        self.assertTrue(rep["rolled_back"])
        np.testing.assert_array_equal(out, sig)

    def test_polyphony_bleed_solo_vs_multipitch_mixture(self):
        sr = 16000
        dur = 2.5
        t_sig = np.arange(int(sr * dur), dtype=np.float64) / float(sr)

        # Solo harmonic singing (f0 = 220 Hz, harmonics 1..5)
        solo = sum((0.25 / (k ** 1.3)) * np.sin(2.0 * np.pi * (220.0 * k) * t_sig) for k in range(1, 6))
        solo = solo.astype(np.float32)

        # Multi-pitch mixture: solo + 2-tone backing chord (277.18 Hz C#4 + 329.63 Hz E4 + harmonics)
        backing = (
            0.22 * np.sin(2.0 * np.pi * 277.18 * t_sig)
            + 0.14 * np.sin(2.0 * np.pi * 554.37 * t_sig)
            + 0.22 * np.sin(2.0 * np.pi * 329.63 * t_sig)
            + 0.14 * np.sin(2.0 * np.pi * 659.25 * t_sig)
        ).astype(np.float32)
        mixture = np.clip(solo + backing, -0.95, 0.95).astype(np.float32)

        t_f = np.arange(0.1, dur - 0.1, 0.02)
        f0_f = np.full_like(t_f, 220.0)
        v_f = np.ones_like(t_f, dtype=bool)

        bleed_solo = estimate_polyphony_bleed(solo, sr, t_f, f0_f, v_f)
        bleed_mix = estimate_polyphony_bleed(mixture, sr, t_f, f0_f, v_f)

        self.assertLess(bleed_solo, 0.15)
        self.assertGreater(bleed_mix, 0.45)

        d_solo = classify_vocal_input(solo, sr, t_f, f0_f, v_f)
        d_mix = classify_vocal_input(mixture, sr, t_f, f0_f, v_f)
        self.assertFalse(d_solo.polyphony_warning)
        self.assertTrue(d_mix.polyphony_warning)
        self.assertTrue(any("bleed" in adv.lower() or "polyphony" in adv.lower() for adv in d_mix.advisories))

    def test_harmonizability_score_bounds_and_monotonicity(self):
        # Extreme/adversarial inputs stay within [0, 100]
        cases = [
            (0.0, 0.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 1.0, 0.0, 0.0),
            (0.0, 500.0, 0.0, 1.0, 1.0),
            (2.0, -300.0, 1.5, -0.1, -0.5),
            (float("nan"), float("inf"), float("nan"), float("nan"), float("nan")),
        ]
        for args in cases:
            s = compute_harmonizability_score(*args)
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 100.0)

        # Clean solo singing > drifting singing > speech > rejected
        s_clean = compute_harmonizability_score(0.80, 5.0, 0.75, 0.0, 0.05)
        s_drift = compute_harmonizability_score(0.80, 120.0, 0.75, 0.0, 0.05)
        s_bleed = compute_harmonizability_score(0.80, 5.0, 0.75, 0.0, 0.65)
        s_speech = compute_harmonizability_score(0.10, 15.0, 0.45, 0.0, 0.10)
        s_clip = compute_harmonizability_score(0.80, 5.0, 0.75, 0.10, 0.05)

        self.assertGreater(s_clean, s_drift)
        self.assertGreater(s_clean, s_bleed)
        self.assertGreater(s_clean, s_speech)
        self.assertEqual(s_clip, 0.0)


if __name__ == "__main__":
    unittest.main()
