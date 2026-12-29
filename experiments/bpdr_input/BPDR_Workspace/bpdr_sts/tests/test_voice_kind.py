import json, shutil, sys, unittest
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "tools"))
from bpdr_sts import voice_kind as V


class Measures(unittest.TestCase):
    def test_moving_pitch_and_level_change_nothing(self):
        t = np.arange(400) * .01; f = 200 * 2 ** (np.repeat([0, 2, 4, 5], 100) / 12); v = np.arange(400) % 50 > 4; B = np.random.default_rng(0).normal(0, 1, (400, 10)); a = V.measure(t, f, v, B); np.testing.assert_allclose(a, V.measure(t, f * 1.5, v, B + 3), atol=1e-6)

    def test_too_little_voice_gives_no_answer(self):
        x = np.zeros(32000); t = np.arange(200) * .01; self.assertIsNone(V.tell(x, 16000, t, np.zeros(200), np.zeros(200, bool))["kind"])


class Service(unittest.TestCase):
    def test_speech_and_hum_are_heard_and_errors_are_clear(self):
        from starlette.testclient import TestClient
        import serve_review as S
        c = TestClient(S.app); E = R.parent / "results/studio/examples"; made = []
        try:
            for f, k in (("speech.wav", "speech"), ("clean_hum.wav", "tune")):
                r = c.post("/api/voice", files={"file": ("a.wav", (E / f).read_bytes())}); self.assertEqual(r.status_code, 200, r.text); o = r.json(); made.append(o["id"]); self.assertEqual(o["kind"], k, o); self.assertTrue(.5 <= o["sure"] <= 1); self.assertTrue(43 <= o["start_midi"] <= 67)
            q = c.post("/api/tune", data={"id": made[1]}); self.assertEqual(q.status_code, 200, q.text); q = q.json(); self.assertTrue(q["chords"]); self.assertEqual(c.get(q["song_url"]).status_code, 200); self.assertEqual(c.post("/api/tune", data={"id": "../x"}).status_code, 404); print(q["key_pc"], q["mode"], [(z["root_pc"], z["quality"]) for z in q["chords"]])
            before = set(p.name for p in S.LIVE_TRY_DIR.iterdir()); self.assertEqual(c.post("/api/voice", files={"file": ("a.wav", (E / "silence.wav").read_bytes())}).status_code, 422); self.assertEqual(c.post("/api/voice", files={"file": ("a.wav", b"not sound")}).status_code, 400); self.assertEqual(c.post("/api/voice").status_code, 400); made += list(set(p.name for p in S.LIVE_TRY_DIR.iterdir()) - before)
        finally:
            [shutil.rmtree(S.LIVE_TRY_DIR / i) for i in made]


if __name__ == "__main__":
    unittest.main()
