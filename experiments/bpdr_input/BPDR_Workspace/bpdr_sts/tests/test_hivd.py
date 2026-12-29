"""Unit tests for Genre-Adaptive Harmony-Implicative Vocal Decoding (HIVD)."""

import unittest
import numpy as np

from bpdr_sts.contracts import SyllableSpan
from bpdr_sts.hivd import _partition_metric_windows, decode_harmony_implicative, harmonic_implication_energy
from bpdr_sts.models import DIATONIC_DEGREE_OFFSETS, predictions_to_target_spans


class TestHIVD(unittest.TestCase):
    def test_harmonic_implication_energy_separates_triad_vs_clashing(self):
        durs = [0.35] * 8
        proms = [0.8] * 8
        ends = [False, False, False, True, False, False, False, True]

        # Clear I (C-E-G-E) -> V (G-B-D-G/C) progression
        coherent = [0.0, 4.0, 7.0, 4.0, 7.0, 11.0, 2.0, 0.0]
        # Clashing / ambiguous cluster ending off-cadence
        clashing = [1.0, 6.0, 11.0, 3.0, 6.0, 10.0, 1.0, 6.0]

        e_coh, st_coh = harmonic_implication_energy(coherent, durs, proms, ends, genre="pop")
        e_cla, st_cla = harmonic_implication_energy(clashing, durs, proms, ends, genre="pop")
        self.assertLess(e_coh, e_cla)
        self.assertGreater(st_coh["implied_chord_tone_fit"], st_cla["implied_chord_tone_fit"])

    def test_all_genre_libraries_and_beam_decoder(self):
        rng = np.random.default_rng(339)
        n = 12
        # Ambiguous near-uniform logits
        logits = rng.normal(0.0, 0.25, size=(n, len(DIATONIC_DEGREE_OFFSETS))).astype(np.float32)
        speech_rel = np.array([-2.0, 0.0, 2.0, 1.0, -1.0, 1.5, 3.0, 0.5, -1.5, 0.0, 2.5, -0.5], dtype=np.float32)
        pred_rel = speech_rel.copy()
        durs = [0.28] * n
        proms = [0.7] * n
        ends = [i in (5, 11) for i in range(n)]

        for genre in ("pop", "jazz", "lofi", "gospel"):
            decoded, diag = decode_harmony_implicative(
                logits,
                pred_rel,
                speech_rel,
                durs,
                proms,
                ends,
                genre=genre,
                harmonic_focus="balanced",
            )
            self.assertEqual(len(decoded), n)
            self.assertLessEqual(diag["e_harm_hivd"], diag["e_harm_greedy"])
            interval_std = float(np.std(np.diff(decoded)))
            self.assertGreater(interval_std, 1.0)

    def test_beat_grid_partition_decode_and_preserve_degrees(self):
        # At 120 BPM (4/4), bar_s = 2.0s. Check bar grouping and cumulative post-warp shift.
        onsets = [0.2, 1.0, 2.2, 3.0]
        durs = [0.4, 0.4, 0.4, 0.4]
        wins_unwarped = _partition_metric_windows(onsets, durs, bpm=120.0, meter=4)
        self.assertEqual(wins_unwarped, [(0, 2), (2, 4)])

        # Stretching first two syllables pushes index 2 past 4.0s into bar 2 (0-indexed)
        warped = [1.5, 1.5, 0.4, 0.4]
        wins_warped = _partition_metric_windows(onsets, durs, bpm=120.0, meter=4, warped_durations_s=warped)
        self.assertEqual(wins_warped, [(0, 1), (1, 2), (2, 4)])

        rng = np.random.default_rng(7)
        n = 8
        logits = rng.normal(0.0, 0.25, size=(n, len(DIATONIC_DEGREE_OFFSETS))).astype(np.float32)
        sp_rel = np.array([0.0, 1.5, 3.0, 1.0, -1.0, 2.0, 4.0, 0.0], dtype=np.float32)
        decoded, diag = decode_harmony_implicative(
            logits,
            sp_rel,
            sp_rel,
            [0.35] * n,
            [0.75] * n,
            [i == n - 1 for i in range(n)],
            genre="pop",
            harmonic_focus="balanced",
            onsets_s=[i * 0.65 for i in range(n)],
            bpm=104.0,
            warped_durations_s=[0.50] * n,
        )
        self.assertEqual(diag["window_mode"], "beat_grid")
        self.assertLessEqual(diag["e_harm_hivd"], diag["e_harm_greedy"])

        # Repeated decoded degree (0.0 -> 0.0 despite large speech delta) is preserved when flag is True
        spans = [
            SyllableSpan(
                span_id=i,
                onset_s=i * 0.4,
                peak_s=i * 0.4 + 0.15,
                offset_s=i * 0.4 + 0.3,
                duration_s=0.3,
                vowel_core_start_s=i * 0.4 + 0.05,
                vowel_core_end_s=i * 0.4 + 0.25,
                median_f0_hz=146.8,
                rel_semitones=0.0 if i == 0 else 2.5,
                f0_slope_semi_per_s=0.2,
                mean_energy_db=-18.0,
            )
            for i in range(3)
        ]
        log_dur = np.zeros(3, dtype=np.float32)
        rep_deg = np.array([0.0, 0.0, 4.0], dtype=np.float32)
        targets_preserved = predictions_to_target_spans(
            spans, 146.8, log_dur, rep_deg, scale="major", snap_to_scale=True, preserve_decoded_degrees=True
        )
        self.assertEqual(targets_preserved[0].target_midi, targets_preserved[1].target_midi)


if __name__ == "__main__":
    unittest.main()
