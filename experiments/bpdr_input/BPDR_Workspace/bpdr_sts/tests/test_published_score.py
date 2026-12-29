import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from published_score import score
T = np.array([[0, .4, 60], [.5, .9, 62], [1, 1.4, 64], [1.5, 2, 65]], float)


class Score(unittest.TestCase):
    def test_perfect_and_whole_octave(self):
        self.assertEqual(score(T, T[:, 0], T[:, 2]), (1, 1)); self.assertEqual(score(T, T[:, 0], T[:, 2] - 12), (0, 1))

    def test_one_note_in_another_octave_is_wrong(self):
        self.assertEqual(score(T, T[:, 0], T[:, 2] + [0, 0, 12, 0]), (.75, .75))

    def test_time_limit_and_extra_notes(self):
        self.assertEqual(score(T, T[:, 0] + .05, T[:, 2])[0], 1); self.assertEqual(score(T, T[:, 0] + .0502, T[:, 2])[0], 0); self.assertAlmostEqual(score(T, np.r_[T[:, 0], 3, 4], np.r_[T[:, 2], 60, 60])[0], .8); self.assertEqual(score(T, [], []), (0, 0))

    def test_one_note_matches_once(self):
        self.assertAlmostEqual(score(T[:1], [0, .02], [60, 60])[0], 2 / 3)


if __name__ == "__main__":
    unittest.main()
