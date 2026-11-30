"""Tests for Praat/Parselmouth TD-PSOLA span repair and Proposal gate/NFR checks."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "source"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bpdr_input.studio import evidence as E, pipeline, span_repair


def _make_detuned_phrase(sr: int = E.SR, shift_c: float = 28.0) -> np.ndarray:
    t = np.arange(int(1.6 * sr)) / sr
    f_ref = 220.0 * (2.0 ** (shift_c / 1200.0))
    env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (1.6 - t) / 0.03)
    return (0.25 * env * (np.sin(2 * np.pi * f_ref * t) + 0.3 * np.sin(4 * np.pi * f_ref * t))).astype(np.float32)


class NfrAndRendererTests(unittest.TestCase):
    def test_parselmouth_span_repair_preserves_length_and_metadata(self):
        x = _make_detuned_phrase()
        trk = E.pesto_track(E.normalize(x))
        span_diag = {
            "tuning_center_cents": 0.0,
            "spans": [{
                "span_id": 0,
                "start_s": 0.15,
                "end_s": 1.45,
                "note_name": "A3",
                "tuning_adjusted_deviation_cents": 28.0,
                "recommended_shift_cents": -28.0,
                "review_repair_candidate": True,
            }],
        }
        rep = span_repair.verify_and_apply_span_repairs(
            x, trk_before=trk, span_diagnostics=span_diag, approved_span_ids=[0], renderer="parselmouth"
        )
        self.assertEqual(len(rep["audio"]), len(x))
        self.assertEqual(rep["renderer"], "parselmouth")
        self.assertTrue(rep["edits"])
        self.assertEqual(rep["edits"][0]["renderer"], "parselmouth")
        self.assertEqual(rep["applied_count"], 1)
        self.assertTrue(rep["edits"][0]["verified"])

    def test_parselmouth_rollback_on_wrong_direction_shift(self):
        x = _make_detuned_phrase(shift_c=28.0)
        trk = E.pesto_track(E.normalize(x))
        span_diag = {
            "tuning_center_cents": 0.0,
            "spans": [{
                "span_id": 0,
                "start_s": 0.15,
                "end_s": 1.45,
                "note_name": "A3",
                "tuning_adjusted_deviation_cents": 28.0,
                "recommended_shift_cents": 28.0,  # pushes error from 28c -> 56c; gate must roll back
                "review_repair_candidate": True,
            }],
        }
        rep = span_repair.verify_and_apply_span_repairs(
            x, trk_before=trk, span_diagnostics=span_diag, approved_span_ids=[0], renderer="parselmouth"
        )
        self.assertEqual(rep["applied_count"], 0)
        self.assertEqual(rep["rolled_back_count"], 1)
        self.assertTrue(np.allclose(rep["audio"], x))

    def test_bad_inputs_rejected_by_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sil = tmp_path / "silence.wav"
            sf.write(sil, np.zeros(2 * E.SR, dtype=np.float32), E.SR, subtype="PCM_16")
            res_sil = pipeline.prepare(sil, tmp_path / "o_sil", with_pyin=False)
            self.assertIn(res_sil["status"], ("TECHNICAL_FAILURE", "RERECORD_REQUIRED"))

            t = np.arange(2 * E.SR) / E.SR
            clipped = np.clip(5.0 * np.sin(2 * np.pi * 220.0 * t), -1.0, 1.0).astype(np.float32)
            clip_p = tmp_path / "clipped.wav"
            sf.write(clip_p, clipped, E.SR, subtype="PCM_16")
            res_clip = pipeline.prepare(clip_p, tmp_path / "o_clip", with_pyin=False)
            self.assertEqual(res_clip["status"], "RERECORD_REQUIRED")

            rng = np.random.default_rng(339)
            noise_p = tmp_path / "white_noise.wav"
            sf.write(noise_p, (0.005 * rng.standard_normal(3 * E.SR)).astype(np.float32), E.SR, subtype="PCM_16")
            res_noise = pipeline.prepare(noise_p, tmp_path / "o_noise", with_pyin=False)
            self.assertEqual(res_noise["status"], "RERECORD_REQUIRED")


if __name__ == "__main__":
    unittest.main()
