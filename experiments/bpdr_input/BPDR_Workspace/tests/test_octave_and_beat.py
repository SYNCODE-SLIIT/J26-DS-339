import unittest

import numpy as np

from bpdr_input.studio import beat_guess as B, chord_preview as P, octave as O


def line(midi, hop=.01):
    m = np.asarray(midi, float); v = np.isfinite(m)
    return {"t": np.arange(len(m)) * hop, "f0": np.where(v, 440 * 2 ** ((m - 69) / 12), np.nan), "voiced": v, "conf": v.astype(float)}


back = lambda t: 69 + 12 * np.log2(t["f0"] / 440)


class OctaveTests(unittest.TestCase):
    def test_repeated_slips_are_folded_back(self):
        m = np.full(500, 50.0)
        for a in range(40, 460, 60):
            m[a:a + 15] = 62
        fixed, s = O.fix_octave_slips(line(m)); np.testing.assert_allclose(back(fixed), 50, atol=1e-6); self.assertAlmostEqual(s, 1.05, places=2)

    def test_one_slip_in_a_good_take_is_left_alone(self):
        m = np.full(500, 50.0); m[100:115] = 62; self.assertEqual(O.fix_octave_slips(line(m))[1], 0.0)

    def test_long_real_octave_leaps_stay(self):
        m = np.concatenate([np.full(100, 50.0 + 12 * (i % 2)) for i in range(6)]); np.testing.assert_allclose(back(O.fix_octave_slips(line(m), .5)[0]), m)

    def test_silence_and_empty(self):
        for m in ([], [np.nan] * 50):
            self.assertEqual(O.fix_octave_slips(line(m))[1], 0.0)


class BeatTests(unittest.TestCase):
    def test_even_tune(self):
        n = [{"onset_s": .4 + i * .6, "duration_s": .55, "pitch_midi": 60 + i % 5} for i in range(20)]; g = B.guess_beat(n)
        self.assertAlmostEqual(g["tempo_bpm"], 100, delta=1); self.assertAlmostEqual(g["first_beat_s"], .4, delta=.05)

    def test_too_few_notes_gives_none(self):
        self.assertIsNone(B.guess_beat([{"onset_s": i, "duration_s": .5, "pitch_midi": 60} for i in range(4)]))

    def test_warnings(self):
        n = lambda ps, d=.5: [{"onset_s": i * .5, "duration_s": d, "pitch_midi": p} for i, p in enumerate(ps)]
        self.assertIn("one note", B.tune_warning(n([50, 51, 50, 51, 50, 50]), 3)); self.assertIsNone(B.tune_warning(n([60, 62, 64, 65, 67]), 3))
        self.assertIn("seconds of singing", B.tune_warning(n([60, 64, 67]), 12)); self.assertIsNotNone(B.tune_warning([], 5))


class SoundTests(unittest.TestCase):
    def test_accompaniment_is_silent_outside_the_chords_and_finite(self):
        y = P.accompany([{"start_s": 1.0, "end_s": 3.4, "midi": [48, 52, 55]}], 1.0, 2.4, 5.0)
        self.assertTrue(np.isfinite(y).all()); self.assertEqual(float(np.abs(y[:22000]).max()), 0.0); self.assertGreater(float(np.abs(y[23000:60000]).max()), .02); self.assertEqual(float(np.abs(y[int(3.7 * 22050):]).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
