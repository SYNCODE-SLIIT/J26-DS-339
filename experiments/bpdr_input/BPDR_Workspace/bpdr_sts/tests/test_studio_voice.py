import sys, unittest
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tests")]
from bpdr_sts import studio_voice as V
from bpdr_sts.decomposition import extract_f0_independent as F0
SR = 22050; TUNE = [60, 62, 64, 65, 67, 67, 64, 60]


def off_key(wrong):
    y, N, at = [np.zeros(SR // 4)], [], .25
    for m, w in zip(TUNE, wrong): t = np.arange(int(.6 * SR)) / SR; f = 440 * 2 ** ((m - 69 + w / 100) / 12); y.append(sum(np.sin(2 * np.pi * f * h * t) / h ** 1.3 for h in range(1, 9)) * .12 * np.minimum(1, np.minimum(t / .03, (t[-1] - t) / .05))); N.append(dict(on=at, off=at + .57, cents=100. * (m - 69) + w, db=-15.)); at += .6
    return np.concatenate(y + [np.zeros(SR // 4)]).astype(np.float32), N


class Studio(unittest.TestCase):
    def test_wrong_notes_become_right(self):
        x, N = off_key([0, 35, -30, 40, -35, 20, -40, 10]); t, f, v = F0(x, SR)[:3]; q = V.polish(x, SR, t, f, v, N, (0, "major"), (100., .25)); self.assertEqual(q["target"]["midi"].tolist(), TUNE); self.assertEqual(q["song"].shape[1], 2); self.assertTrue(np.isfinite(q["song"]).all()); self.assertLessEqual(np.abs(q["song"]).max(), .96); t, f, v = F0(q["voice"], SR)[:3]
        for a, z, m in zip(q["target"]["start"], q["target"]["end"], TUNE): i = (t > a + .1) & (t < z - .08) & np.asarray(v, bool); self.assertLess(abs(np.median(1200 * np.log2(np.asarray(f)[i] / 440)) - 100 * (m - 69)), 15)

    def test_voice_and_chords_stay_in_the_chosen_key(self):
        x, N = off_key([0, 35, -30, 40, -35, 20, -40, 10]); t, f, v = F0(x, SR)[:3]
        for key, mode in ((0, "major"), (9, "minor"), (1, "major"), (10, "major")):
            q = V.polish(x, SR, t, f, v, N, (key, mode), (100., .25)); scale = {(key + s) % 12 for s in (V.MAJOR if mode == "major" else V.MINOR)}; self.assertEqual((q["key_pc"], q["mode"]), (key, mode))
            for line in [q["target"]["midi"], *q["harmony"]]: self.assertTrue({int(m) % 12 for m in line} <= scale)

    def test_harmony_follows_the_rules(self):
        rng = np.random.default_rng(0)
        for mode, home in (("major", "M"), ("minor", "m")):
            for key in range(12):
                scale = [(key + s) % 12 for s in (V.MAJOR if mode == "major" else V.MINOR)]; m = [k for k in rng.integers(55, 75, 40) if k % 12 in scale]; n = len(m); ch = [(4. * i, 4., 0 if i % 2 else 7, home if i % 2 else "M") for i in range(n)]; up, down = V.harmony(m, np.arange(n) * 1., np.ones(n), key, mode, ch)
                for i, (a, b, c) in enumerate(zip(m, up, down)): tones = [(key + ch[i // 4][2] + s) % 12 for s in V.Q[ch[i // 4][3]]]; self.assertTrue(b % 12 in tones and c % 12 in tones); self.assertTrue(3 <= b - a <= 9 and 3 <= a - c <= 9)


if __name__ == "__main__":
    unittest.main()
