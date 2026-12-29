import io, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np, soundfile as sf, torch
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
from starlette.testclient import TestClient
import serve_review as S
from bpdr_sts import beat_judge as B, hum_reader as H, key_judge as K, reader_app as A
from bpdr_sts.hum_tune import read_hum
from test_judges import tune


def small_file(folder):
    """untrained models: enough to test the way through the app"""
    torch.manual_seed(0); p = Path(folder) / "app.pt"; torch.save(dict(finder=H.HumReader().state_dict(), cut=.4, key=[K.KeyJudge().state_dict() for _ in range(2)], beat=[B.BeatJudge().state_dict() for _ in range(2)]), p); return p


def sung(sr=16000):
    y = [np.zeros(sr // 2)]
    for m in (60, 62, 64, 65, 67, 67, 64, 60): t = np.arange(int(.5 * sr)) / sr; f = 440 * 2 ** ((m - 69) / 12); y.append(sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 6)) * .15 * np.minimum(1, np.minimum(t / .03, (t[-1] - t) / .08)))
    b = io.BytesIO(); sf.write(b, np.concatenate(y + [np.zeros(sr // 2)]), sr, format="WAV"); return b.getvalue()


class App(unittest.TestCase):
    def test_no_file_means_none(self):
        self.assertIsNone(A.load(Path("nowhere/app.pt")))

    def test_judge_gives_chances_and_different_beats(self):
        with tempfile.TemporaryDirectory() as d: g = A.load(small_file(d)).judge(tune())
        self.assertEqual(len(g["keys"]), 24); self.assertAlmostEqual(sum(k["chance"] for k in g["keys"]), 1, places=1); c = [k["chance"] for k in g["keys"]]; self.assertEqual(c, sorted(c, reverse=True)); on = np.array([n["on"] for n in tune()]); self.assertGreaterEqual(len(g["beats"]), 2)
        for i, a in enumerate(g["beats"]):
            for b in g["beats"][i + 1:]: self.assertLess(B.agree(on, (on - b["first_beat_s"]) * b["tempo_bpm"] / 60, a["tempo_bpm"], a["first_beat_s"]), .7)

    def test_count_heard_by_the_person_wins(self):
        n = tune(wait=.5); guide = dict(key_pc=0, mode="major", tempo_bpm=90., first_beat_s=.5); self.assertEqual(read_hum(n, guide=guide, beat_hint=(120., 0.))["tempo_bpm"], read_hum(n, guide=guide)["tempo_bpm"])

    def way(self, file):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(S, "LIVE_TRY_DIR", Path(d)), mock.patch.object(A.load, "__defaults__", (file,)):
            c = TestClient(S.app); v = c.post("/api/voice", files=dict(file=("a.wav", sung(), "audio/wav"))); self.assertEqual(v.status_code, 200, v.text); i = v.json()["id"]
            return c.post("/api/tune", data=dict(id=i)), c.post("/api/tune", data=dict(id=i, key="1", beat="1")), c.post("/api/tune", data=dict(id=i, key="9"))

    def test_old_rules_without_file(self):
        a, _, bad = self.way(Path("nowhere/app.pt")); self.assertEqual(a.status_code, 200, a.text); self.assertIsNone(a.json()["guess"]); self.assertEqual((a.json()["key_pc"], a.json()["mode"]), (0, "major")); self.assertEqual(bad.status_code, 400)

    def test_models_and_choice(self):
        notes = lambda self, *a: tune()                                # the untrained note finder finds nothing useful
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.Reader, "notes", notes): a, b, _ = self.way(small_file(d))
        self.assertEqual(a.status_code, 200, a.text); a, b = a.json(), b.json(); self.assertEqual((a["key_pc"], a["mode"]), (a["guess"]["keys"][0]["key_pc"], a["guess"]["keys"][0]["mode"])); self.assertEqual((b["key_pc"], b["mode"]), (a["guess"]["keys"][1]["key_pc"], a["guess"]["keys"][1]["mode"])); self.assertEqual((b["guess"]["key"], b["guess"]["beat"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
