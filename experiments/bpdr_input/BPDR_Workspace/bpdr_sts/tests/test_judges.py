import sys, unittest
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
from bpdr_sts import beat_judge as B, key_judge as K
from bpdr_sts.hum_tune import read_hum

M = [60, 62, 64, 65, 67, 67, 69, 67, 65, 64, 62, 60, 64, 62, 60, 60]


def tune(up=0., bpm=90, wait=.5): b = 60 / bpm; return [dict(on=wait + i * b, off=wait + (i + .8) * b, cents=100. * (m - 69) + 100 * up, db=-10. + (i % 4 == 0)) for i, m in enumerate(M)]


class Judges(unittest.TestCase):
    def test_true_beat_is_an_option(self):
        n = tune(); F, G, A = B.views(n); on = np.array([x["on"] for x in n]); q = [B.agree(on, np.arange(16.), *a) for a in A]; self.assertEqual(max(q), 1.0); self.assertEqual(F.shape, (B.TOP * 4, 16, B.NOTE_IN)); self.assertTrue(np.isfinite(F).all() and np.isfinite(G).all())

    def test_height_does_not_change_the_beat_view(self):
        np.testing.assert_allclose(B.views(tune())[0], B.views(tune(up=3.4))[0], atol=1e-4)

    def test_equal_options_are_added(self):
        A = np.array([[90, .5], [90, .5], [90, .5 + 60 / 90]]); i, p, s = B.together(np.array([.3, .3, .4]), A, np.array([x["on"] for x in tune()])); self.assertIn(i, (0, 1)); self.assertAlmostEqual(p, .6); self.assertAlmostEqual(s[2], .4)

    def test_moving_the_tune_moves_the_key(self):
        a, b = K.views(tune()), K.views(tune(up=2)); np.testing.assert_allclose(a[0], b[2], atol=1e-3); np.testing.assert_allclose(a[12], b[14], atol=1e-3); np.testing.assert_allclose(a, K.views(tune(up=.3)), atol=1e-2)

    def test_beat_hint_is_used(self):
        r = read_hum(tune(), key_hint=(0, "major"), beat_hint=(90, .5 - 60 / 90)); self.assertAlmostEqual(r["tempo_bpm"], 90); self.assertAlmostEqual(r["versions"]["close"][0]["beat"] % 4, 1, places=2)


if __name__ == "__main__":
    unittest.main()
