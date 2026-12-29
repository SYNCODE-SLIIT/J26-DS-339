"""Tests for note repair (untrained singers)."""
from pathlib import Path
import sys, tempfile, unittest
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from bpdr_sts.decomposition import extract_f0_independent
from bpdr_sts.note_repair import plan_note_repair, repair_singing
from bpdr_sts.pipeline import process_vocal_file

SR = 16000
TUNE = [60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60]


def sing(errors, vib=0.0, dur=0.4):
    out, ph = [], 0.0
    for m, e in zip(TUNE, errors):
        t = np.arange(int(SR * dur)) / SR
        f = 440 * 2 ** ((m - 69 + e / 100 + vib / 100 * np.sin(2 * np.pi * 5.5 * t)) / 12)
        p = ph + 2 * np.pi * np.cumsum(f) / SR; ph = p[-1]
        env = np.minimum(1, np.minimum(t, dur - t) / 0.03)
        out.append(0.3 * env * (np.sin(p) + 0.5 * np.sin(2 * p) + 0.25 * np.sin(3 * p)))
    return np.concatenate(out).astype(np.float32)


def heard(x, dur=0.4):
    t, f, v, _ = extract_f0_independent(x, SR)
    return np.array([np.median(69 + 12 * np.log2(f[v & (t > i * dur + .1) & (t < (i + 1) * dur - .1)] / 440)) for i in range(len(TUNE))])


class TestNoteRepair(unittest.TestCase):
    ERR = [0, 45, -40, 30, -45, 40, 0, -35, 45, -30, 10]

    def test_off_key_notes_move_to_the_tune_and_length_is_kept(self):
        x = sing(self.ERR); t, f, v, _ = extract_f0_independent(x, SR)
        y, rep = repair_singing(x, SR, t, f, v, key_hint=(0, "major"))
        self.assertTrue(rep["applied"]); self.assertEqual(len(x), len(y))
        # Shifts are certainty-weighted, so 45-cent errors shrink clearly but not to zero.
        self.assertLess(np.abs(heard(y) - TUNE).mean(), 0.75 * np.abs(heard(x) - TUNE).mean())
        self.assertLess(np.abs(heard(y) - TUNE).max(), 0.5)
        self.assertGreater(np.abs(heard(x) - TUNE).max(), 0.35)

    def test_in_tune_singing_is_bit_identical(self):
        x = sing([0] * 11, vib=20); t, f, v, _ = extract_f0_independent(x, SR)
        y, rep = repair_singing(x, SR, t, f, v)
        self.assertFalse(rep["applied"]); np.testing.assert_array_equal(x, y)

    def test_unsure_notes_move_less_than_hard_snapping(self):
        t = np.arange(220) * .01; m = np.repeat([60, 62.5, 64.4, 65, 66.6, 60], [40, 40, 40, 40, 40, 20]); f = 440 * 2 ** ((m - 69) / 12); v = np.ones(220, bool)
        soft, hard = (plan_note_repair(t, f, v, method=k)["notes"][1].shift_cents for k in ("context", "hard"))
        self.assertLess(abs(soft), abs(hard))

    def test_vibrato_survives(self):
        x = sing(self.ERR, vib=40); t, f, v, _ = extract_f0_independent(x, SR)
        c = plan_note_repair(t, f, v)["correction_cents"]
        mid = (t > 0.55) & (t < 0.7)
        self.assertLess(np.ptp(c[mid]), 25)   # correction does not cancel an 80-cent vibrato swing

    def test_empty_and_unvoiced_are_safe(self):
        t = np.arange(50) * .01
        self.assertFalse(plan_note_repair(t, np.full(50, np.nan), np.zeros(50, bool))["applied"])

    def test_pipeline_intents(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.wav"; sf.write(p, sing(self.ERR), SR, subtype="PCM_24")
            r = process_vocal_file(p, Path(d) / "s", intent="singing", key_hint=(0, "major"), enable_preprocess=False)
            self.assertEqual(r["status"], "ACCEPT_NOTES_REPAIRED"); self.assertEqual(r["note_repair"]["key_pc"], 0)
            r = process_vocal_file(p, Path(d) / "t", intent="speaking", enable_preprocess=False)
            self.assertNotIn(r["status"], ("ACCEPT_NOTES_REPAIRED", "ACCEPT_DRIFT_CORRECTED"))
            with self.assertRaises(ValueError): process_vocal_file(p, Path(d) / "u", intent="x")

    def test_web_endpoint(self):
        from starlette.testclient import TestClient
        from serve_review import app
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.wav"; sf.write(p, sing(self.ERR), SR, subtype="PCM_24"); c = TestClient(app)
            r = c.post("/api/try", files={"file": ("a.wav", p.read_bytes(), "audio/wav")}, data={"intent": "singing", "key": "0:major"})
            self.assertEqual(r.status_code, 200); self.assertEqual(r.json()["status"], "ACCEPT_NOTES_REPAIRED")
            r = c.post("/api/try", files={"file": ("a.wav", p.read_bytes(), "audio/wav")}, data={"intent": "bogus"})
            self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
