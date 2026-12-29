"""Unit tests for parameter-matched neural BPDR-STS v2, EntangledSTS v2, and phrase-aware decomposition."""

import unittest
import numpy as np
import torch

from bpdr_sts.contracts import SyllableSpan
from bpdr_sts.decomposition import analyze_phrase_structure, plan_heuristic_musical_targets
from bpdr_sts.models import (
    BOUNDARY_FEATURE_DIM,
    NUM_DIATONIC_DEGREES,
    PITCH_FEATURE_DIM,
    BPDRCNNBiGRUModel,
    BPDRSTSModel,
    EntangledSTSModel,
    build_model,
    cadential_resolution_loss,
    contour_consistency_loss,
    count_parameters,
    diatonic_degree_ce_loss,
    diatonic_scale_loss,
    interval_variance_loss,
    predictions_to_target_spans,
    spans_to_feature_tensors,
)


def _dummy_spans(n: int = 6, pause_after_idx: int = 2):
    spans = []
    t = 0.1
    for i in range(n):
        dur = 0.20 + 0.03 * (i % 3)
        spans.append(
            SyllableSpan(
                span_id=i + 1,
                onset_s=t,
                peak_s=t + 0.5 * dur,
                offset_s=t + dur,
                duration_s=dur,
                vowel_core_start_s=t + 0.03,
                vowel_core_end_s=t + dur - 0.02,
                median_f0_hz=150.0 + 10.0 * i,
                rel_semitones=-2.0 + 1.0 * i,
                f0_slope_semi_per_s=4.0 * ((-1) ** i),
                mean_energy_db=-16.0 + i,
            )
        )
        gap = 0.30 if i == pause_after_idx else 0.08
        t += dur + gap
    return spans


class TestBpdrStsModels(unittest.TestCase):
    def test_phrase_structure_and_v2_heuristic(self):
        spans = _dummy_spans(6, pause_after_idx=2)
        info = analyze_phrase_structure(spans, pause_threshold_s=0.22)
        self.assertEqual(info["is_phrase_end"], [False, False, True, False, False, True])
        self.assertEqual(info["is_phrase_start"], [True, False, False, True, False, False])
        self.assertEqual(info["phrase_id"], [0, 0, 0, 1, 1, 1])
        self.assertTrue(all(0.0 <= p <= 1.0 for p in info["prominence"]))

        speaker_hz = 165.0
        spoken_midi = 69.0 + 12.0 * np.log2(speaker_hz / 440.0)
        targets = plan_heuristic_musical_targets(spans, speaker_hz, scale="major", bpm=100.0)
        self.assertEqual(len(targets), 6)

        # Singing register lift (+4 to +5 st above spoken median)
        med_target_midi = float(np.median([t.target_midi for t in targets]))
        self.assertGreaterEqual(med_target_midi - spoken_midi, 2.5)

        # Phrase-final sustain (1.8x-2.6x) and cadential resolution onto tonic (1) or dominant (5)
        self.assertGreaterEqual(targets[2].duration_scale, 1.8)
        self.assertGreaterEqual(targets[5].duration_scale, 1.8)
        self.assertLessEqual(targets[5].duration_scale, 2.6)
        tonic_pc = int(round(spoken_midi + 4.5)) % 12
        dom_pc = (tonic_pc + 7) % 12
        self.assertIn(targets[2].target_midi % 12, (tonic_pc, dom_pc))
        self.assertEqual(targets[5].target_midi % 12, tonic_pc)

    def test_parameter_parity_and_forward_pass(self):
        entangled = build_model("entangled")
        bpdr = build_model("bpdr_bigru")
        cnn_bigru = build_model("bpdr_cnn_bigru")
        self.assertIsInstance(entangled, EntangledSTSModel)
        self.assertIsInstance(bpdr, BPDRSTSModel)
        self.assertIsInstance(cnn_bigru, BPDRCNNBiGRUModel)
        with self.assertRaises(ValueError):
            build_model("unknown_arch")

        p_ent = count_parameters(entangled)
        p_bpdr = count_parameters(bpdr)
        p_cnn = count_parameters(cnn_bigru)
        for name_a, pa, name_b, pb in (
            ("entangled", p_ent, "bpdr_bigru", p_bpdr),
            ("entangled", p_ent, "bpdr_cnn_bigru", p_cnn),
            ("bpdr_bigru", p_bpdr, "bpdr_cnn_bigru", p_cnn),
        ):
            diff_ratio = abs(pa - pb) / max(pa, pb)
            self.assertLessEqual(diff_ratio, 0.15, f"Param mismatch: {name_a}={pa}, {name_b}={pb}")

        spans = _dummy_spans(6)
        xb, xp = spans_to_feature_tensors(spans, total_duration_s=2.5)
        self.assertEqual(xb.shape, (6, BOUNDARY_FEATURE_DIM))
        self.assertEqual(xp.shape, (6, PITCH_FEATURE_DIM))

        tb = torch.from_numpy(xb).unsqueeze(0)
        tp = torch.from_numpy(xp).unsqueeze(0)
        for model in (entangled, bpdr, cnn_bigru):
            model.eval()
            d_pred, p_pred, ortho = model(tb, tp)
            self.assertEqual(d_pred.shape, (1, 6))
            self.assertEqual(p_pred.shape, (1, 6))
            self.assertTrue(torch.isfinite(ortho).all())

            d2, p2, logits, ortho2 = model.forward_with_logits(tb, tp)
            self.assertEqual(logits.shape, (1, 6, NUM_DIATONIC_DEGREES))
            self.assertTrue(torch.allclose(d_pred, d2))
            self.assertTrue(torch.allclose(p_pred, p2))

            model.train()
            d3, p3, _, ortho3 = model.forward_with_logits(tb, tp)
            loss = d3.pow(2).mean() + p3.pow(2).mean() + 0.05 * ortho3
            loss.backward()

    def test_contour_diatonic_variance_and_cadence_losses(self):
        sp = torch.tensor([[0.0, 2.0, 1.0, 4.0]])
        mask = torch.ones_like(sp)
        same_dir = torch.tensor([[0.0, 4.0, 2.0, 8.0]])
        inv_dir = -same_dir
        self.assertAlmostEqual(float(contour_consistency_loss(same_dir, sp, mask)), 0.0, places=5)
        self.assertAlmostEqual(float(contour_consistency_loss(inv_dir, sp, mask)), 2.0, places=5)

        on_scale = torch.tensor([[0.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0, 12.0]])
        off_scale = torch.tensor([[0.5, 1.5, 3.5, 6.5, 7.5, 9.5, 10.5, 11.5]])
        self.assertAlmostEqual(float(diatonic_scale_loss(on_scale, torch.ones_like(on_scale))), 0.0, places=5)
        self.assertAlmostEqual(float(diatonic_scale_loss(off_scale, torch.ones_like(off_scale))), 0.5, places=5)

        # Interval variance loss penalizes flat monotone much more than expressive melody
        target = torch.tensor([[-3.0, 0.0, 4.0, 2.0, 7.0, 0.0]])
        flat = torch.zeros_like(target)
        m6 = torch.ones_like(target)
        self.assertGreater(
            float(interval_variance_loss(flat, target, m6)),
            float(interval_variance_loss(target, target, m6)) + 3.0,
        )

        # Diatonic degree CE loss is finite and positive
        logits = torch.zeros((1, 6, NUM_DIATONIC_DEGREES))
        ce = diatonic_degree_ce_loss(logits, target, m6)
        self.assertGreater(float(ce), 1.0)

        # Cadential resolution loss is 0 on tonic/dominant and >0 on leading tone
        is_end = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]])
        cad_good = torch.tensor([[2.0, 4.0, 7.0, 5.0, 2.0, 0.0]])
        cad_bad = torch.tensor([[2.0, 4.0, 11.0, 5.0, 2.0, 1.0]])
        self.assertAlmostEqual(float(cadential_resolution_loss(cad_good, is_end, m6)), 0.0, places=5)
        self.assertGreater(float(cadential_resolution_loss(cad_bad, is_end, m6)), 0.5)

    def test_predictions_to_target_spans_ablation_modes(self):
        spans = _dummy_spans(5, pause_after_idx=2)
        log_d = np.full(5, 0.45, dtype=np.float32)
        rel_p = np.array([-2.0, 0.0, 2.0, 4.0, 0.0], dtype=np.float32)

        t_full = predictions_to_target_spans(spans, 180.0, log_d, rel_p, ablation_mode="full")
        self.assertEqual(len(t_full), 5)
        self.assertTrue(all(t.duration_scale > 1.0 for t in t_full))
        # Phrase-final syllables sustained >= 1.85x
        self.assertGreaterEqual(t_full[2].duration_scale, 1.85)
        self.assertGreaterEqual(t_full[4].duration_scale, 1.85)
        # Singing register lift applied
        spoken_midi = 69.0 + 12.0 * np.log2(180.0 / 440.0)
        self.assertGreater(float(np.median([t.target_midi for t in t_full])) - spoken_midi, 2.5)

        t_pitch = predictions_to_target_spans(spans, 180.0, log_d, rel_p, ablation_mode="pitch_only")
        self.assertTrue(all(t.duration_scale == 1.0 for t in t_pitch))

        t_dur = predictions_to_target_spans(spans, 180.0, log_d, rel_p, ablation_mode="duration_only")
        self.assertTrue(all(t.duration_scale > 1.0 for t in t_dur))
        # Duration-only keeps spoken pitch register (no register lift)
        self.assertLess(abs(float(np.median([t.target_midi for t in t_dur])) - spoken_midi), 2.0)

        # Genre-profile kwargs: register_lift_st, scale, max_dur_scale
        t_genre = predictions_to_target_spans(
            spans,
            180.0,
            np.full(5, 1.2, dtype=np.float32),
            rel_p,
            scale="minor",
            max_dur_scale=2.1,
            register_lift_st=2.0,
        )
        self.assertEqual(len(t_genre), 5)
        self.assertTrue(all(t.duration_scale <= 2.1 for t in t_genre))
        self.assertLess(
            float(np.median([t.target_midi for t in t_genre])),
            float(np.median([t.target_midi for t in t_full])),
        )


if __name__ == "__main__":
    unittest.main()
