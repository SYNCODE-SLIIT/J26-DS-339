import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools"), str(R / "tests")]
from starlette.testclient import TestClient
import listen_app as A, voice_package as V
from test_voice_package import VoicePackage

class ListenPage(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.keep = mock.patch.object(A, "KEEP", Path(tempfile.mkdtemp())); c.keep.start(); c.web = TestClient(A.app); c.raw = VoicePackage._wave(None).read_bytes(); c.G = mock.patch.object(V.game_notes, "notes", return_value=[[i * .5, i * .5 + .45, float(m)] for i, m in enumerate([60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 60])]); c.G.start()
        make = V.make; c.make_plain = staticmethod(make); c.M = mock.patch.object(V, "make", side_effect=lambda p, genre=None, kind_from_user=None: make(p, genre, kind_from_user or "singing")); c.M.start(); c.r = c.web.post("/api/record", content=c.raw).json()
    @classmethod
    def tearDownClass(c): c.M.stop(); c.G.stop(); c.keep.stop()
    def package(self): return json.loads((A.KEEP / self.r["id"] / "package.json").read_text(encoding="utf-8"))
    def test_versions_play_and_differ(self):
        self.assertEqual(self.r["state"], "listen"); self.assertEqual(self.r["versions"], 3); S = [self.web.get(f"/api/{self.r['id']}/version_{i}.wav") for i in range(3)]; self.assertTrue(all(s.status_code == 200 for s in S)); self.assertEqual(len({s.content for s in S}), 3)
        self.assertEqual(len({(k["key_pc"] + 3 * (k["mode"] == "minor")) % 12 for k in self.package()["key"]["choices"]}), 3)
    def test_choice_by_ear_goes_into_the_package(self):
        self.assertEqual(self.web.post(f"/api/{self.r['id']}/choose", json=dict(version=1, tries=[0, 1])).status_code, 200); p = self.package(); self.assertEqual(p["key"]["source"], "user_by_ear"); self.assertEqual(p["key"]["tonic_pc"], p["key"]["choices"][1]["key_pc"]); self.assertEqual(p["choice"]["tries"], [0, 1])
        for v in (7, -1, "x", True, None): self.assertEqual(self.web.post(f"/api/{self.r['id']}/choose", json=dict(version=v)).status_code, 400)
    def test_own_key(self):
        self.assertEqual(self.web.post(f"/api/{self.r['id']}/key", json=dict(key_pc=2, mode="minor")).status_code, 200); self.assertEqual(self.web.get(f"/api/{self.r['id']}/own.wav").status_code, 200); self.assertEqual(self.web.post(f"/api/{self.r['id']}/key", json=dict(key_pc=40, mode="minor")).status_code, 400)
    def test_talking_silence_and_wrong_input(self):
        with mock.patch.object(V, "make", return_value=dict(status="needs_tune")): self.assertEqual(self.web.post("/api/record", content=self.raw).json()["state"], "talking")
        import io, numpy as np, soundfile as sf
        b = io.BytesIO(); sf.write(b, np.zeros(22050 * 3), 22050, format="WAV"); self.assertEqual(self.web.post("/api/record", content=b.getvalue()).json()["state"], "again"); self.assertEqual(self.web.post("/api/record", content=b"hello").status_code, 400); self.assertEqual(self.web.get("/api/0000000000000000/version_0.wav").status_code, 404); self.assertEqual(self.web.get(f"/api/{self.r['id']}/voice.wav").status_code, 404); self.assertEqual(TestClient(A.app, base_url="http://evil.example").get("/").status_code, 400)
    def test_maybe_talking_gives_music_and_a_button(self):
        real = V.heard
        with mock.patch.object(V, "heard", side_effect=lambda k: dict(real(k), kind="humming", sure=.3, maybe_talking=True)), mock.patch.object(V, "make", side_effect=self.make_plain): j = self.web.post("/api/record", content=self.raw).json()
        self.assertEqual((j["state"], j["maybe_talking"]), ("listen", True)); f = A.KEEP / j["id"] / "package.json"; p = json.loads(f.read_text()); self.assertIn("This may be talking, not a tune.", p["warnings"]); self.assertEqual(self.web.post(f"/api/{j['id']}/talking").json()["state"], "talking"); p = json.loads(f.read_text()); self.assertEqual((p["status"], p["kind"]["value"], p["kind"]["source"], p["kind"]["system_guess"]), ("needs_tune", "speech", "user", "humming")); self.assertNotIn("This may be talking, not a tune.", p["warnings"]); self.assertEqual(self.web.post("/api/0123456789abcdef/talking").status_code, 404)
    def test_with_and_without_safe_notes(self):
        import numpy as np, safe_mix as X
        i = self.r["id"]; self.assertEqual(self.web.post(f"/api/{i}/compared", json=dict(choice="a")).status_code, 404)
        with mock.patch.object(X, "risk", return_value=np.zeros(12)): self.assertEqual(self.web.post(f"/api/{i}/compare").json(), dict(same=True)); self.assertEqual(self.web.get(f"/api/{i}/two_a.wav").content, self.web.get(f"/api/{i}/two_b.wav").content)
        with mock.patch.object(X, "risk", return_value=np.eye(12)[7]): self.assertEqual(self.web.post(f"/api/{i}/compare").json(), dict(same=False))        # which one is safe is not told yet
        self.assertNotEqual(self.web.get(f"/api/{i}/two_a.wav").content, self.web.get(f"/api/{i}/two_b.wav").content); self.assertEqual(self.web.post(f"/api/{i}/compared", json=dict(choice="x")).status_code, 400); r = self.web.post(f"/api/{i}/compared", json=dict(choice="b")).json(); self.assertIn(r["safe"], "ab"); self.assertTrue(0 < r["left_out"] < r["notes"]); self.assertEqual(self.web.post(f"/api/{i}/compared", json=dict(choice="a")).json()["choice"], "b"); self.assertEqual(self.web.post("/api/0123456789abcdef/compare").status_code, 404)
    def test_only_the_left_out_note_disappears(self):
        import numpy as np, safe_mix as X
        from bpdr_sts import song_maker as SM
        a = ([(0., 4., 0, "M")], 48, .5, 0., 2.5, 22050, False); full = SM.band(*a); self.assertTrue(np.allclose(full, X.band(*a, [{0, 4, 7}]))); y = X.band(*a, [{0, 7}]); p = lambda s, m: np.abs(np.fft.rfft(s[:44100] * np.hanning(44100)))[int(round(2 * 440 * 2 ** ((m - 69) / 12)))]
        self.assertLess(p(y, 64), .15 * p(full, 64)); self.assertLess(p(y, 76), .05 * p(full, 76)); self.assertAlmostEqual(p(y, 60) / p(full, 60), 1, delta=.05); self.assertAlmostEqual(p(y, 55) / p(full, 55), 1, delta=.05)
    def test_risk_counts_all_likely_keys(self):
        import safe_mix as X
        N = [dict(on=i * .5, off=i * .5 + .45, cents=100. * (m - 69), db=-20.) for i, m in enumerate([60, 64, 67, 65, 62, 59, 60, 67, 64, 60])]; r = X.risk(N); self.assertEqual(len(r), 12); self.assertTrue(((r >= -1e-9) & (r <= 1)).all()); self.assertLess(r[0], X.CUT); self.assertGreater(r[1], X.CUT); self.assertGreater(r[6], r[7])
    def test_delete_removes_everything(self):
        i = self.web.post("/api/record", content=self.raw).json()["id"]; self.assertTrue((A.KEEP / i).is_dir()); self.web.delete(f"/api/{i}"); self.assertFalse((A.KEEP / i).exists())
    def test_no_musical_words_on_the_main_page(self):
        import re
        h = re.sub(r"<(script|style|details).*?</\1>", "", (R / "web/listen.html").read_text(encoding="utf-8"), flags=re.S); t = re.sub(r"<[^>]+>", " ", h).lower(); self.assertFalse([w for w in ("chord", "key", "major", "minor", "tempo", "bpm", "pitch", "beat") if re.search(rf"\b{w}s?\b", t)])
if __name__ == "__main__": unittest.main()
