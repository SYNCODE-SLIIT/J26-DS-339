import sys, unittest
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
from bpdr_sts import hum_reader as H


def hum(sr=16000):
    t = np.arange(int(3 * sr)) / sr; f = np.repeat([220., 247., 262.], sr); x = np.sin(2 * np.pi * np.cumsum(f) / sr) * .3; g = np.arange(0, 2.99, .01); return x, sr, g, f[(g * sr).astype(int)], np.ones(len(g), bool)


class Reader(unittest.TestCase):
    def test_loudness_and_rate_change_little(self):
        x, sr, t, f, v = hum(); a = H.features(x, sr, t, f, v); np.testing.assert_allclose(a, H.features(x * .5, sr, t, f, v), atol=.02); self.assertEqual(a.shape[1], H.BANDS + 5); self.assertAlmostEqual(len(a), 301, delta=1); b = H.features(x, sr, t, f * 1.5, v); np.testing.assert_allclose(a[:, H.BANDS:], b[:, H.BANDS:], atol=1e-4)

    def test_notes_from_chances(self):
        s = np.zeros(100); s[[10, 40, 42, 70]] = .9, .9, .5, .8; on = np.ones(100); on[60:70] = 0; n = H.to_notes(s, on); self.assertEqual(len(n), 3); self.assertAlmostEqual(n[1][1], 1.2); self.assertAlmostEqual(n[0][1], n[1][0], delta=.02); self.assertEqual(H.to_notes(np.zeros(50), np.ones(50)), [])

    def test_pitch_of_notes_and_empty_notes(self):
        x, sr, t, f, v = hum(); v[200:] = False; n = H.with_pitch([[0., 1.], [1., 2.], [2.2, 2.9]], t, f, v, np.zeros(len(t))); self.assertEqual(len(n), 2); self.assertAlmostEqual(n[0]["cents"], -1200, delta=5); self.assertTrue(all(np.isfinite(q["cents"]) for q in n))

    def test_model_shape(self):
        self.assertEqual(tuple(H.HumReader().eval()(torch.zeros(2, 200, H.BANDS + 5)).shape), (2, 100, 2))


if __name__ == "__main__":
    unittest.main()
