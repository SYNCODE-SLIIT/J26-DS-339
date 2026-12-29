"""End-to-end tests for bpdr_sts.pipeline.process_vocal_file (Modes 1, 2, 3 + Reject + Genres)."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf

import bpdr_sts.pipeline as pipeline_mod
from bpdr_sts.pipeline import process_vocal_file, resolve_default_checkpoint
from bpdr_sts.vocoder import available_backends


def _make_clean_singing(sr: int = 16000) -> np.ndarray:
    chunks = []
    for f in (220.0, 261.63, 293.66, 329.63):
        t = np.arange(int(sr * 0.45)) / sr
        env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (0.45 - t) / 0.03)
        chunks.append((0.35 * env * np.sin(2.0 * np.pi * f * t)).astype(np.float32))
        chunks.append(np.zeros(int(sr * 0.05), dtype=np.float32))
    return np.concatenate(chunks)


def _make_drifting_singing(sr: int = 16000, drift_cents: float = 120.0) -> np.ndarray:
    """Clean stepped singing notes whose tonal center drifts linearly by drift_cents over ~5.6 s."""
    base_notes = (220.0, 246.9417, 261.6256, 293.6648, 329.6276, 293.6648, 261.6256, 220.0)
    note_s = 0.65
    gap_s = 0.05
    step_s = note_s + gap_s
    total_s = len(base_notes) * step_s
    n_total = int(round(total_s * sr))
    t_all = np.arange(n_total, dtype=np.float64) / float(sr)
    f_inst = np.zeros(n_total, dtype=np.float64)
    env = np.zeros(n_total, dtype=np.float64)
    for idx, f0 in enumerate(base_notes):
        i0 = int(round(idx * step_s * sr))
        i1 = min(n_total, i0 + int(round(note_s * sr)))
        t_local = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        drift_c = drift_cents * (t_all[i0:i1] / max(total_s, 1e-6))
        f_inst[i0:i1] = f0 * (2.0 ** (drift_c / 1200.0))
        env[i0:i1] = np.clip(np.minimum(1.0, t_local / 0.03) * np.minimum(1.0, (note_s - t_local) / 0.03), 0.0, 1.0)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    sig = sum((1.0 / (k ** 1.4)) * np.sin(k * phase) for k in range(1, 6))
    sig = 0.40 * env * (sig / max(float(np.max(np.abs(sig))), 1e-9))
    return sig.astype(np.float32)


def _make_gliding_speech(sr: int = 16000) -> np.ndarray:
    chunks = []
    for fa, fb, dur in [(180, 120, 0.22), (140, 210, 0.24), (200, 130, 0.22), (150, 230, 0.24)]:
        t = np.arange(int(sr * dur)) / sr
        f = np.linspace(fa, fb, len(t))
        env = np.sin(np.pi * t / dur)
        chunks.append((0.35 * env * np.sin(2.0 * np.pi * np.cumsum(f) / sr)).astype(np.float32))
        chunks.append(np.zeros(int(sr * 0.12), dtype=np.float32))
    return np.concatenate(chunks)


class TestPipeline(unittest.TestCase):
    def test_pipeline_routing_and_outputs(self):
        sr = 16000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 0. Silence -> RERECORD_REQUIRED
            sil_wav = root / "silence.wav"
            sf.write(sil_wav, np.zeros(sr, dtype=np.float32), sr, subtype="PCM_24")
            res_sil = process_vocal_file(sil_wav, root / "out_sil")
            self.assertEqual(res_sil["status"], "RERECORD_REQUIRED")
            self.assertIsNone(res_sil["accepted_audio"])
            self.assertGreaterEqual(res_sil["harmonizability_score_before"], 0.0)

            # 1. Clean singing -> Mode 1 ACCEPT_UNCHANGED (0.0 diff)
            sing_wav = root / "sing.wav"
            sf.write(sing_wav, _make_clean_singing(sr), sr, subtype="PCM_24")
            res_sing = process_vocal_file(sing_wav, root / "out_sing")
            self.assertEqual(res_sing["status"], "ACCEPT_UNCHANGED")
            self.assertIsNotNone(res_sing["accepted_sha256"])
            self.assertLessEqual(res_sing["passthrough_max_abs_diff"], 1e-5)
            self.assertEqual(res_sing["harmonizability_score_before"], res_sing["harmonizability_score_after"])
            self.assertIn("preprocess_report", res_sing)
            self.assertFalse(res_sing["preprocess_report"].get("applied_hdemucs", False))
            self.assertFalse(res_sing["preprocess_report"].get("applied_denoise", False))

            # 2. Amateur drifting singing -> Mode 2 ACCEPT_DRIFT_CORRECTED
            if available_backends()["parselmouth"]:
                drift_wav = root / "drift.wav"
                sf.write(drift_wav, _make_drifting_singing(sr, drift_cents=150.0), sr, subtype="PCM_24")
                res_drift = process_vocal_file(drift_wav, root / "out_drift")
                self.assertEqual(res_drift["status"], "ACCEPT_DRIFT_CORRECTED")
                self.assertTrue(Path(res_drift["accepted_audio"]).is_file())
                self.assertLess(
                    abs(res_drift["drift_repair"]["drift_after_cents"]),
                    abs(res_drift["drift_repair"]["drift_before_cents"]),
                )
                self.assertGreaterEqual(
                    res_drift["harmonizability_score_after"],
                    res_drift["harmonizability_score_before"],
                )

            # 3. Gliding speech -> Mode 3 ACCEPT_MUSICALIZED with genre + tessitura
            if available_backends()["parselmouth"]:
                sp_wav = root / "speech.wav"
                sf.write(sp_wav, _make_gliding_speech(sr), sr, subtype="PCM_24")
                res_sp = process_vocal_file(sp_wav, root / "out_sp", genre="lofi")
                self.assertEqual(res_sp["status"], "ACCEPT_MUSICALIZED")
                self.assertEqual(res_sp["genre"], "lofi")
                self.assertIn("preprocess_report", res_sp)
                self.assertIsNotNone(res_sp.get("tessitura"))
                self.assertIn(res_sp["tessitura"]["tessitura"], ("low", "mid", "high"))
                self.assertTrue(Path(res_sp["accepted_audio"]).is_file())
                self.assertGreater(res_sp["metrics"]["plateau_fraction_after"], res_sp["metrics"]["plateau_fraction_before"])
                self.assertGreater(res_sp["harmonizability_score_after"], res_sp["harmonizability_score_before"])

    def test_resolve_default_checkpoint_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v21_path = root / "bpdr_best_v2_1.pt"
            v2_path = root / "bpdr_v2.pt"
            v1_path = root / "bpdr_no_ortho.pt"
            v1_path.write_bytes(b"v1")

            with patch.object(pipeline_mod, "V2_1_CHECKPOINT", v21_path), patch.object(
                pipeline_mod, "V2_CHECKPOINT", v2_path
            ), patch.object(pipeline_mod, "DEFAULT_CHECKPOINT", v1_path):
                self.assertEqual(resolve_default_checkpoint(), v1_path)
                v2_path.write_bytes(b"v2")
                self.assertEqual(resolve_default_checkpoint(), v2_path)
                v21_path.write_bytes(b"v2.1")
                self.assertEqual(resolve_default_checkpoint(), v21_path)


if __name__ == "__main__":
    unittest.main()
