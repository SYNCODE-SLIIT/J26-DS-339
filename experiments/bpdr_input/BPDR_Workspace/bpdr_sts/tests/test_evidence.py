import sys, unittest
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
from bpdr_sts import evidence_data as D
from bpdr_sts.evidence_model import EvidenceModel, inputs, pooled


def curve(cents, n=200): return dict(c=np.full(n, float(cents)), v=np.ones(n, bool), e=np.zeros(n))


class Steps(unittest.TestCase):
    P = [((.2, .4), (.5, 1.5), "a"), ((.4, .5), (1.5, 2.0), "b")]

    def test_pitch_step_never_changes_length_and_length_step_does(self):
        A, B = curve(0), curve(0); B["c"] = 300 * np.sin(np.arange(200) / 9); n = [len(D.morph(dict(A), dict(B), self.P, a, .5)["c"]) for a in (0, .5, 1)]; self.assertEqual(len(set(n)), 1); self.assertLess(len(D.morph(dict(A), dict(B), self.P, 0, 0)["c"]), len(D.morph(dict(A), dict(B), self.P, 0, 1)["c"]))

    def test_ends_are_the_two_recordings(self):
        A, B = curve(0), curve(0); A["c"] = np.linspace(-200, 200, 200); B["c"] = 300 * np.sin(np.arange(200) / 9)
        a, b = (D.morph(dict(A), dict(B), self.P, k, .5)["c"] for k in (0, 1)); m = D.morph(dict(A), dict(B), self.P, .5, .5)["c"]; np.testing.assert_allclose(m, (a + b) / 2, atol=1e-9); self.assertGreater(np.abs(a - b).max(), 50)

    def test_groups_share_no_song(self):
        S = [{p.stem for w in g for p in (D.NUS / w / "read").glob("*.wav")} for g in D.GROUPS]; self.assertEqual(sum(map(len, S)), len(set().union(*S)))


class Model(unittest.TestCase):
    def test_key_and_level_do_not_matter(self):
        c = 100 * np.random.default_rng(0).normal(0, 1, 120).cumsum(); v = np.ones(120, bool); e = np.random.default_rng(1).normal(-20, 5, 120); np.testing.assert_allclose(inputs(c, v, e), inputs(c + 700, v, e + 12), atol=1e-4)

    def test_starts_as_the_simple_method_and_ignores_padding(self):
        torch.manual_seed(0); M = EvidenceModel().eval(); x = torch.randn(1, 40, 6); p = torch.zeros(1, 10, dtype=torch.bool); h, ev = M(x, p); self.assertEqual(float(M.notes(h, ev, torch.ones(1, 3, 10) / 10, torch.randn(1, 3, 9)).abs().max()), 0.0)
        X = torch.cat([x, torch.zeros(1, 40, 6)], 1); q = torch.cat([p, torch.ones(1, 10, dtype=torch.bool)], 1); far = M(X, q)[1][:, :7]; torch.testing.assert_close(far, ev[:, :7], atol=1e-4, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
