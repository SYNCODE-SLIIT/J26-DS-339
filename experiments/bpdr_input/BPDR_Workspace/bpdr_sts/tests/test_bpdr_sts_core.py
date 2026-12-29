"""Unit and integration tests for the bpdr_sts core package."""

import unittest
import numpy as np

from bpdr_sts import (
    MusicalTargetSpan,
    VocalMode,
    available_backends,
    classify_vocal_input,
    compute_plateau_fraction,
    evaluate_musicalization,
    extract_disentangled_prosody,
    extract_f0_independent,
    musicalize_waveform,
    plan_heuristic_musical_targets,
)
from bpdr_sts.genre_profiles import GENRE_PROFILES, GenreProfile, get_genre_profile
from bpdr_sts.vocoder import (
    MAX_VOWEL_DURATION_SCALE,
    _attenuate_inter_phrase_breaths,
    _build_target_f0_curve,
    _clamp_upward_target_f0,
    _clean_f0_contour,
    _warp_world_features,
    apply_clarity_polish,
)


def _make_sine_phrase(sr: int = 16000, freqs=(220.0, 261.63, 293.66, 329.63), dur_each: float = 0.45) -> np.ndarray:
    chunks = []
    for f in freqs:
        t = np.arange(int(sr * dur_each)) / sr
        env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (dur_each - t) / 0.03)
        chunks.append((0.35 * env * np.sin(2.0 * np.pi * f * t)).astype(np.float32))
        chunks.append(np.zeros(int(sr * 0.05), dtype=np.float32))
    return np.concatenate(chunks)


def _make_gliding_speech_like(sr: int = 16000, dur_s: float = 2.4) -> np.ndarray:
    # 5 short syllable bursts with rapid continuous pitch glides (mimics speech prosody)
    chunks = []
    syll_specs = [(180, 120, 0.22), (140, 210, 0.24), (200, 130, 0.22), (150, 230, 0.25), (210, 115, 0.26)]
    for f0_a, f0_b, dur in syll_specs:
        t = np.arange(int(sr * dur)) / sr
        f_inst = np.linspace(f0_a, f0_b, len(t))
        phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
        env = np.sin(np.pi * t / dur)
        chunks.append((0.35 * env * np.sin(phase)).astype(np.float32))
        chunks.append(np.zeros(int(sr * 0.12), dtype=np.float32))
    return np.concatenate(chunks)


class TestBpdrStsCore(unittest.TestCase):
    def test_gate_rejects_silence_and_clipping(self):
        sr = 16000
        t = np.arange(0, 1.0, 0.01)
        f0 = np.full_like(t, 220.0)
        v = np.ones_like(t, dtype=bool)

        silent = np.zeros(sr, dtype=np.float32)
        d_sil = classify_vocal_input(silent, sr, t, f0, v)
        self.assertEqual(d_sil.mode, VocalMode.REJECT)

        clipped = np.ones(sr, dtype=np.float32)
        d_clip = classify_vocal_input(clipped, sr, t, f0, v)
        self.assertEqual(d_clip.mode, VocalMode.REJECT)

    def test_gate_routes_clean_singing_and_gliding_speech(self):
        sr = 16000
        sing = _make_sine_phrase(sr)
        t_s, f0_s, v_s, _ = extract_f0_independent(sing, sr)
        d_sing = classify_vocal_input(sing, sr, t_s, f0_s, v_s)
        self.assertEqual(d_sing.mode, VocalMode.CLEAN_SINGING)
        self.assertGreater(d_sing.plateau_fraction, 0.5)

        speech = _make_gliding_speech_like(sr)
        t_p, f0_p, v_p, _ = extract_f0_independent(speech, sr)
        d_speech = classify_vocal_input(speech, sr, t_p, f0_p, v_p)
        self.assertEqual(d_speech.mode, VocalMode.SPEECH_OR_SPEAK_SINGING)
        self.assertLess(d_speech.plateau_fraction, 0.25)

    def test_decomposition_and_target_planning(self):
        sr = 16000
        speech = _make_gliding_speech_like(sr)
        t, f0, v, _ = extract_f0_independent(speech, sr)
        prosody = extract_disentangled_prosody(speech, sr, t, f0, v)
        self.assertGreater(prosody["speaker_median_hz"], 80.0)
        self.assertGreaterEqual(len(prosody["spans"]), 3)

        targets = plan_heuristic_musical_targets(prosody["spans"], prosody["speaker_median_hz"])
        self.assertEqual(len(targets), len(prosody["spans"]))
        for tgt in targets:
            self.assertGreater(tgt.target_f0_hz, 60.0)
            self.assertGreater(tgt.target_duration_s, 0.05)

    @unittest.skipUnless(available_backends()["parselmouth"], "parselmouth not installed")
    def test_parselmouth_musicalization_increases_plateaus(self):
        sr = 16000
        speech = _make_gliding_speech_like(sr)
        t, f0, v, _ = extract_f0_independent(speech, sr)
        prosody = extract_disentangled_prosody(speech, sr, t, f0, v)
        targets = plan_heuristic_musical_targets(prosody["spans"], prosody["speaker_median_hz"])

        synth, rep = musicalize_waveform(speech, sr, targets, t, f0, v, backend="parselmouth")
        self.assertTrue(np.isfinite(synth).all())
        self.assertGreater(len(synth), int(sr * 0.5))
        self.assertEqual(rep.spans_applied, len(targets))

        m = evaluate_musicalization(speech, synth, sr, targets)
        self.assertGreater(m["plateau_fraction_after"], m["plateau_fraction_before"])
        self.assertGreaterEqual(m["scale_adherence_after"], 0.6)
        self.assertGreaterEqual(m["prosodic_contour_spearman"], 0.8)
        self.assertLessEqual(rep.peak_amplitude, 0.95)
        self.assertLessEqual(float(np.max(np.abs(synth))), 0.95 + 1e-6)

    def test_genre_profiles_all_four_genres(self):
        self.assertEqual(set(GENRE_PROFILES.keys()), {"pop", "jazz", "lofi", "gospel"})

        pop = get_genre_profile("pop")
        self.assertIsInstance(pop, GenreProfile)
        self.assertEqual(pop.register_lift_st, 3.0)
        self.assertEqual(pop.scale, "major")
        self.assertEqual(pop.bpm, 104.0)
        self.assertEqual(pop.max_dur_scale, 1.75)
        self.assertEqual(pop.vibrato_cents, 15.0)
        self.assertEqual(pop.vibrato_hz, 5.3)
        self.assertEqual(pop.scoop_cents, -28.0)
        self.assertEqual(pop.presence_db, 2.0)
        self.assertIsNone(pop.lowpass_hz)
        self.assertEqual(pop.reverb_wet, 0.08)

        jazz = get_genre_profile("Jazz")
        self.assertEqual(jazz.register_lift_st, 2.5)
        self.assertEqual(jazz.scale, "major")
        self.assertEqual(jazz.bpm, 92.0)
        self.assertEqual(jazz.max_dur_scale, 1.80)
        self.assertEqual(jazz.vibrato_cents, 13.0)
        self.assertEqual(jazz.vibrato_hz, 5.0)
        self.assertEqual(jazz.scoop_cents, -32.0)
        self.assertEqual(jazz.presence_db, 1.0)
        self.assertEqual(jazz.lowpass_hz, 7800.0)
        self.assertEqual(jazz.reverb_wet, 0.10)

        lofi = get_genre_profile("lo-fi")
        self.assertEqual(lofi.register_lift_st, 1.8)
        self.assertEqual(lofi.scale, "pentatonic")
        self.assertEqual(lofi.bpm, 82.0)
        self.assertEqual(lofi.max_dur_scale, 1.85)
        self.assertEqual(lofi.vibrato_cents, 10.0)
        self.assertEqual(lofi.vibrato_hz, 4.8)
        self.assertEqual(lofi.scoop_cents, -22.0)
        self.assertEqual(lofi.presence_db, 0.0)
        self.assertEqual(lofi.lowpass_hz, 6000.0)
        self.assertEqual(lofi.reverb_wet, 0.11)

        gospel = get_genre_profile("GOSPEL")
        self.assertEqual(gospel.register_lift_st, 3.5)
        self.assertEqual(gospel.scale, "major")
        self.assertEqual(gospel.bpm, 96.0)
        self.assertEqual(gospel.max_dur_scale, 2.00)
        self.assertEqual(gospel.vibrato_cents, 20.0)
        self.assertEqual(gospel.vibrato_hz, 5.5)
        self.assertEqual(gospel.scoop_cents, -38.0)
        self.assertEqual(gospel.presence_db, 2.5)
        self.assertIsNone(gospel.lowpass_hz)
        self.assertEqual(gospel.reverb_wet, 0.12)

        for profile in GENRE_PROFILES.values():
            self.assertLessEqual(profile.max_dur_scale, MAX_VOWEL_DURATION_SCALE)

        with self.assertRaises(Exception):
            pop.bpm = 120.0  # type: ignore[misc]
        with self.assertRaises(ValueError):
            get_genre_profile("metal")

    def test_breath_attenuation_reduces_gap_rms_and_preserves_syllables(self):
        sr = 16000
        dur_s = 1.60
        n = int(sr * dur_s)
        rng = np.random.default_rng(339)
        t = np.arange(n) / sr

        # Two voiced syllables [0.10, 0.45] and [0.85, 1.30] with a 0.40 s inter-phrase breath gap [0.45, 0.85]
        # and a short 0.10 s gap [1.30, 1.40] before a third syllable [1.40, 1.55] (must NOT be attenuated)
        audio = 0.08 * rng.standard_normal(n).astype(np.float64)
        s0 = (t >= 0.10) & (t <= 0.45)
        s1 = (t >= 0.85) & (t <= 1.30)
        s2 = (t >= 1.40) & (t <= 1.55)
        audio[s0] = 0.35 * np.sin(2.0 * np.pi * 220.0 * t[s0])
        audio[s1] = 0.35 * np.sin(2.0 * np.pi * 261.63 * t[s1])
        audio[s2] = 0.35 * np.sin(2.0 * np.pi * 293.66 * t[s2])

        spans = [
            MusicalTargetSpan(0, 0.10, 0.45, 0.14, 0.41, 220.0, 220.0, 57, 0.35, 1.0),
            MusicalTargetSpan(1, 0.85, 1.30, 0.89, 1.26, 261.63, 261.63, 60, 0.45, 1.0),
            MusicalTargetSpan(2, 1.40, 1.55, 1.42, 1.53, 293.66, 293.66, 62, 0.15, 1.0),
        ]
        out = _attenuate_inter_phrase_breaths(audio, sr, spans, min_gap_s=0.18, atten_db=-14.0)

        # Syllable interiors must be 100% untouched
        self.assertAlmostEqual(float(np.max(np.abs(out[s0] - audio[s0]))), 0.0, places=12)
        self.assertAlmostEqual(float(np.max(np.abs(out[s1] - audio[s1]))), 0.0, places=12)
        self.assertAlmostEqual(float(np.max(np.abs(out[s2] - audio[s2]))), 0.0, places=12)

        # Inter-phrase gap interior [0.55, 0.75] must be attenuated by ~14 dB
        gap_mid = (t >= 0.55) & (t <= 0.75)
        rms_before = float(np.sqrt(np.mean(audio[gap_mid] ** 2)))
        rms_after = float(np.sqrt(np.mean(out[gap_mid] ** 2)))
        atten_measured_db = 20.0 * np.log10(rms_after / max(rms_before, 1e-12))
        self.assertAlmostEqual(atten_measured_db, -14.0, delta=0.5)

        # Short gap (< 0.18 s) [1.31, 1.39] must remain untouched
        short_gap = (t >= 1.31) & (t <= 1.39)
        self.assertAlmostEqual(float(np.max(np.abs(out[short_gap] - audio[short_gap]))), 0.0, places=12)

    def test_wide_leap_pitch_clamping_and_extended_legato_glide(self):
        # 1. Direct soft-tanh upward shift compression check (v3 comfort-zone defaults: soft=4.5, hard=6.0)
        src = 200.0
        # +4.0 st (<= 4.5 st) stays unclamped
        tgt_4 = src * (2.0 ** (4.0 / 12.0))
        self.assertAlmostEqual(_clamp_upward_target_f0(tgt_4, src), tgt_4, places=6)

        # +9.0 st (> 4.5 st) is soft-compressed strictly into (4.5, 6.0) st
        tgt_9 = src * (2.0 ** (9.0 / 12.0))
        clamped_9 = _clamp_upward_target_f0(tgt_9, src)
        shift_9 = 12.0 * np.log2(clamped_9 / src)
        self.assertGreater(shift_9, 4.5)
        self.assertLess(shift_9, 6.0)

        # Extreme +24.0 st never exceeds +6.0 st hard cap
        clamped_24 = _clamp_upward_target_f0(src * 4.0, src)
        shift_24 = 12.0 * np.log2(clamped_24 / src)
        self.assertLessEqual(shift_24, 6.0 + 1e-9)

        # Caller max_up_st override for tessitura adaptation
        clamped_cap5 = _clamp_upward_target_f0(src * 2.0, src, max_up_st=5.0)
        self.assertLessEqual(12.0 * np.log2(clamped_cap5 / src), 5.0 + 1e-9)
        clamped_cap8 = _clamp_upward_target_f0(src * 2.0, src, max_up_st=8.0)
        self.assertGreater(12.0 * np.log2(clamped_cap8 / src), 6.0)
        self.assertLessEqual(12.0 * np.log2(clamped_cap8 / src), 8.0 + 1e-9)

        # 2. End-to-end _build_target_f0_curve clamping + 55 ms legato glide on >= 5 st leap
        t = np.arange(0.0, 1.10, 0.002)
        orig_f0 = np.full_like(t, 200.0)
        v = (t >= 0.05) & (t <= 1.05)
        spans = [
            MusicalTargetSpan(0, 0.05, 0.45, 0.08, 0.42, 200.0, 200.0, 55, 0.40, 1.0),
            # Legato leap from 200 Hz up to requested 440 Hz (+13.6 st -> clamped into (4.5, 6.0] st, leap > 5 st)
            MusicalTargetSpan(1, 0.47, 0.95, 0.50, 0.92, 200.0, 440.0, 69, 0.48, 1.0),
        ]
        curve = _build_target_f0_curve(t, orig_f0, v, spans, vibrato_cents=0.0)

        # Steady region of span 1 must stay strictly within (4.5, 6.0] st above source
        steady_f0 = float(np.median(curve[(t >= 0.60) & (t <= 0.85)]))
        steady_shift_st = 12.0 * np.log2(steady_f0 / 200.0)
        self.assertGreater(steady_shift_st, 4.5)
        self.assertLessEqual(steady_shift_st, 6.0)

        # At 42 ms into span 1 (t = 0.512 s), a 40 ms glide would already be finished,
        # but the 55 ms wide-leap legato glide should still be gliding strictly below steady_f0.
        at_42ms = float(curve[int(np.argmin(np.abs(t - 0.512)))])
        self.assertLess(at_42ms, steady_f0 * 0.985)

    def test_warp_world_features_stretches_vowel_core(self):
        t_w = np.arange(0.0, 1.0, 0.01)
        f0_w = np.where((t_w >= 0.10) & (t_w <= 0.60), 220.0, 0.0)
        sp = np.ones((len(t_w), 16), dtype=np.float64)
        ap = np.full((len(t_w), 16), 0.1, dtype=np.float64)
        spans = [
            MusicalTargetSpan(0, 0.10, 0.60, 0.20, 0.50, 220.0, 261.63, 60, 0.50, 2.0),
        ]
        f0_out, sp_out, ap_out = _warp_world_features(t_w, f0_w, sp, ap, spans, frame_period_ms=10.0)
        # Vowel core length is 0.30 s stretched 2.0x -> +0.30 s (+30 frames)
        self.assertGreaterEqual(len(f0_out), len(t_w) + 28)
        self.assertEqual(sp_out.shape, (len(f0_out), 16))
        self.assertEqual(ap_out.shape, (len(f0_out), 16))
        self.assertTrue(np.isfinite(f0_out).all())

    @unittest.skipUnless(available_backends()["parselmouth"], "parselmouth not installed")
    def test_musicalize_waveform_genre_profiles(self):
        sr = 16000
        speech = _make_gliding_speech_like(sr)
        t, f0, v, _ = extract_f0_independent(speech, sr)
        prosody = extract_disentangled_prosody(speech, sr, t, f0, v)
        targets = plan_heuristic_musical_targets(prosody["spans"], prosody["speaker_median_hz"])

        for g in ("pop", "jazz", "lofi", "gospel"):
            synth, rep = musicalize_waveform(speech, sr, targets, t, f0, v, backend="parselmouth", genre=g)
            self.assertTrue(np.isfinite(synth).all())
            self.assertLessEqual(rep.peak_amplitude, 0.95)
            self.assertLessEqual(float(np.max(np.abs(synth))), 0.95 + 1e-6)

    @unittest.skipUnless(available_backends()["world"], "pyworld not installed")
    def test_world_vowel_stretch_and_genre(self):
        sr = 16000
        speech = _make_gliding_speech_like(sr)
        t, f0, v, _ = extract_f0_independent(speech, sr)
        prosody = extract_disentangled_prosody(speech, sr, t, f0, v)
        base_targets = plan_heuristic_musical_targets(prosody["spans"], prosody["speaker_median_hz"])
        stretched = [
            MusicalTargetSpan(
                span_id=sp.span_id,
                onset_s=sp.onset_s,
                offset_s=sp.offset_s,
                vowel_core_start_s=sp.vowel_core_start_s,
                vowel_core_end_s=sp.vowel_core_end_s,
                source_f0_hz=sp.source_f0_hz,
                target_f0_hz=sp.target_f0_hz,
                target_midi=sp.target_midi,
                target_duration_s=sp.target_duration_s,
                duration_scale=2.0,
            )
            for sp in base_targets
        ]
        synth, rep = musicalize_waveform(
            speech, sr, stretched, t, f0, v, backend="world", apply_duration_warp=True, genre="lofi"
        )
        self.assertTrue(np.isfinite(synth).all())
        self.assertEqual(rep.backend, "world")
        self.assertGreater(rep.output_duration_s, rep.input_duration_s * 1.15)
        self.assertLessEqual(rep.peak_amplitude, 0.95)
        self.assertLessEqual(float(np.max(np.abs(synth))), 0.95 + 1e-6)

    def test_clean_f0_contour_fixes_octave_errors_and_creaky_spikes(self):
        t = np.arange(0.0, 0.50, 0.01)
        f0 = np.full_like(t, 200.0)
        v = np.ones_like(t, dtype=bool)
        # Inject octave-halving (vocal fry) and octave-doubling glitches
        f0[10:12] = 100.0
        f0[25] = 410.0
        f0[35] = 70.0
        cleaned, clean_v = _clean_f0_contour(t, f0, v)
        self.assertTrue(clean_v[10:12].all())
        self.assertTrue(np.all(np.abs(cleaned[5:45] - 200.0) < 15.0))

    def test_target_f0_curve_scoop_legato_and_delayed_vibrato(self):
        t = np.arange(0.0, 1.20, 0.005)
        orig_f0 = np.full_like(t, 220.0)
        v = (t >= 0.05) & (t <= 1.15)
        spans = [
            MusicalTargetSpan(
                span_id=0,
                onset_s=0.05,
                offset_s=0.55,
                vowel_core_start_s=0.09,
                vowel_core_end_s=0.50,
                source_f0_hz=220.0,
                target_f0_hz=261.63,
                target_midi=60,
                target_duration_s=0.50,
                duration_scale=1.0,
            ),
            # Adjacent legato syllable (gap = 0.02 s <= 0.09 s) jumping up a major third (+4.0 st, inside comfort zone)
            MusicalTargetSpan(
                span_id=1,
                onset_s=0.57,
                offset_s=1.10,
                vowel_core_start_s=0.61,
                vowel_core_end_s=1.05,
                source_f0_hz=261.63,
                target_f0_hz=329.63,
                target_midi=64,
                target_duration_s=0.53,
                duration_scale=1.0,
            ),
        ]
        curve = _build_target_f0_curve(t, orig_f0, v, spans)

        # 1. Phrase onset scoop: pitch at onset is below target, settles near target by 90 ms
        onset_idx = int(np.argmin(np.abs(t - 0.055)))
        steady_idx = int(np.argmin(np.abs(t - 0.140)))
        self.assertLess(curve[onset_idx], 261.63 * 0.99)
        self.assertAlmostEqual(curve[steady_idx], 261.63, delta=4.0)

        # 2. Delayed organic FM vibrato: flat before 160 ms, modulated (+/- ~15 cents) after 260 ms
        pre_vib = curve[(t >= 0.10) & (t <= 0.19)]
        post_vib = curve[(t >= 0.30) & (t <= 0.48)]
        pre_cents = 1200.0 * np.log2(pre_vib / 261.63)
        post_cents = 1200.0 * np.log2(post_vib / 261.63)
        self.assertLess(float(np.std(pre_cents)), 4.0)
        self.assertGreater(float(np.max(np.abs(post_cents))), 8.0)
        self.assertLess(float(np.max(np.abs(post_cents))), 24.0)

        # 3. Legato glide: at onset of span 1 (0.575 s), pitch starts near span 0 and glides toward 329.63 Hz
        leg_start = int(np.argmin(np.abs(t - 0.575)))
        leg_mid = int(np.argmin(np.abs(t - 0.590)))
        leg_end = int(np.argmin(np.abs(t - 0.650)))
        self.assertLess(curve[leg_start], 280.0)
        self.assertGreater(curve[leg_mid], curve[leg_start])
        self.assertAlmostEqual(curve[leg_end], 329.63, delta=6.0)

    def test_organic_micro_prosody_and_consonant_preservation(self):
        t = np.arange(0.0, 0.70, 0.005)
        # Natural speaker contour with +/-25 cents arch inside vowel core and lower pitch at consonant edges
        arch_cents = 25.0 * np.sin(2.0 * np.pi * (t - 0.14) / 0.42)
        orig_f0 = 200.0 * (2.0 ** (arch_cents / 1200.0))
        v = (t >= 0.05) & (t <= 0.65)
        spans = [
            MusicalTargetSpan(
                span_id=0,
                onset_s=0.05,
                offset_s=0.65,
                vowel_core_start_s=0.14,
                vowel_core_end_s=0.56,
                source_f0_hz=200.0,
                target_f0_hz=240.0,
                target_midi=59,
                target_duration_s=0.60,
                duration_scale=1.0,
            )
        ]
        curve = _build_target_f0_curve(t, orig_f0, v, spans, vibrato_cents=0.0, scoop_cents=0.0)

        # Inside vowel core [0.18, 0.52]: plateau should preserve ~22% of natural micro-prosody (not dead-flat)
        core_m = (t >= 0.18) & (t <= 0.52)
        curve_dev_c = 1200.0 * np.log2(curve[core_m] / np.median(curve[core_m]))
        orig_dev_c = 1200.0 * np.log2(orig_f0[core_m] / np.median(orig_f0[core_m]))
        corr = float(np.corrcoef(curve_dev_c, orig_dev_c)[0, 1])
        self.assertGreater(corr, 0.95)
        self.assertGreater(float(np.std(curve_dev_c)), 2.5)
        self.assertLess(float(np.max(np.abs(curve_dev_c))), 10.0)

        # Consonant edge (t = 0.055 s) stays much closer to natural pitch (~200 Hz) than vowel core (~240 Hz)
        edge_idx = int(np.argmin(np.abs(t - 0.055)))
        core_idx = int(np.argmin(np.abs(t - 0.350)))
        self.assertLess(abs(curve[edge_idx] - orig_f0[edge_idx]), abs(curve[edge_idx] - 240.0))
        self.assertLess(abs(curve[core_idx] - 240.0), 4.0)

    @unittest.skipUnless(available_backends()["parselmouth"], "parselmouth not installed")
    def test_parselmouth_vowel_stretch_capped_at_2_0x_and_clarity_polish(self):
        sr = 16000
        speech = _make_gliding_speech_like(sr)
        t, f0, v, _ = extract_f0_independent(speech, sr)
        prosody = extract_disentangled_prosody(speech, sr, t, f0, v)
        base_targets = plan_heuristic_musical_targets(prosody["spans"], prosody["speaker_median_hz"])
        # Request an excessive 2.8x stretch and verify it is capped at <= 2.0x
        stretched_targets = [
            MusicalTargetSpan(
                span_id=sp.span_id,
                onset_s=sp.onset_s,
                offset_s=sp.offset_s,
                vowel_core_start_s=sp.vowel_core_start_s,
                vowel_core_end_s=sp.vowel_core_end_s,
                source_f0_hz=sp.source_f0_hz,
                target_f0_hz=sp.target_f0_hz,
                target_midi=sp.target_midi,
                target_duration_s=sp.target_duration_s,
                duration_scale=2.8,
            )
            for sp in base_targets
        ]
        capped_targets = [
            MusicalTargetSpan(
                span_id=sp.span_id,
                onset_s=sp.onset_s,
                offset_s=sp.offset_s,
                vowel_core_start_s=sp.vowel_core_start_s,
                vowel_core_end_s=sp.vowel_core_end_s,
                source_f0_hz=sp.source_f0_hz,
                target_f0_hz=sp.target_f0_hz,
                target_midi=sp.target_midi,
                target_duration_s=sp.target_duration_s,
                duration_scale=2.0,
            )
            for sp in base_targets
        ]
        synth_28, rep_28 = musicalize_waveform(
            speech, sr, stretched_targets, t, f0, v, backend="parselmouth", clarity_enhance=True
        )
        synth_20, rep_20 = musicalize_waveform(
            speech, sr, capped_targets, t, f0, v, backend="parselmouth", clarity_enhance=False
        )
        self.assertTrue(np.isfinite(synth_28).all())
        self.assertGreater(rep_28.output_duration_s, rep_28.input_duration_s * 1.10)
        # 2.8x request must be capped identically to 2.0x
        self.assertAlmostEqual(rep_28.output_duration_s, rep_20.output_duration_s, delta=0.02)
        self.assertLessEqual(rep_28.peak_amplitude, 0.95)
        self.assertLessEqual(float(np.max(np.abs(synth_28))), 0.95 + 1e-6)

        # Direct clarity polish helper check (cleanly handles no neural enhancer installed)
        polished, polish_warns = apply_clarity_polish(synth_20, sr)
        self.assertEqual(polished.shape, synth_20.shape)
        self.assertTrue(np.isfinite(polished).all())
        self.assertLessEqual(float(np.max(np.abs(polished))), 0.95 + 1e-6)
        self.assertIsInstance(polish_warns, list)


if __name__ == "__main__":
    unittest.main()
