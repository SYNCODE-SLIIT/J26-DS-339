"""python -m unittest discover -s tests   (from the component1 folder; the last class needs the melody part)"""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import component1.handover as H
NOTES = np.array([[.5, .4, 60.], [1., .4, 62.], [1.5, .4, 64.]])
def heard(notes=NOTES, talking=0.): return dict(notes=notes, talking=talking, voiced=.8, times=[0., .1], f0=[None, 220.])
def reacts(x): return np.array([[.5, .4, 60], [1.08 - .06 * (1 - abs(x[int(.95 * H.SR)]) / .5), .4, 62], [1.5, .4, 64]])

class Method(unittest.TestCase):
    def test_gain_touches_only_its_side(self):
        n = 4 * H.SR; g = 20 * np.log10(H.gain(np.array([-1., 0., 1.]), np.array([1., 2., 3.]), n)); t = np.arange(n) / H.SR
        self.assertAlmostEqual(g[np.searchsorted(t, .95)], -18, 1); self.assertAlmostEqual(g[np.searchsorted(t, 3.035)], -12, 1)
        self.assertTrue((g[(t > 1.02) & (t < 2.98)] == 0).all()); self.assertLessEqual(g.max(), 0)
    def test_late_is_plus_and_missing_is_one(self): self.assertTrue(np.allclose(H.errors(np.array([[1.04, .3, 60], [1.95, .3, 62]]), np.array([[1., .5, 60.], [2., .5, 62.], [3., .5, 64.]])), [.04, -.05, 1.]))
    def test_goes_back_when_it_does_not_help(self):
        x = np.ones(3 * H.SR); y, k, _, _ = H.shape(x, NOTES, lambda z: NOTES + [.1, 0, 0]); self.assertTrue((x == y).all()); self.assertFalse(k.any())
    def test_reader_with_no_notes(self): self.assertFalse(H.shape(np.ones(3 * H.SR), NOTES, lambda z: np.zeros((0, 3)))[1].any())

class HandOver(unittest.TestCase):
    def setUp(self): self.t = tempfile.TemporaryDirectory(); self.d = Path(self.t.name); self.addCleanup(self.t.cleanup); m = mock.patch.object(H, "listen", side_effect=lambda x: heard()); self.listen = m.start(); self.addCleanup(m.stop)
    def go(self, x, sr=H.SR, reader=reacts): sf.write(self.d / "a.wav", x, sr); return H.prepare(self.d / "a.wav", self.d / "o", reader)
    def test_length_rate_and_status(self):
        for sr in (16000, 22050, 44100, 48000):
            n = int(2.5 * sr) + 7; r = self.go(np.full((n, 2), .5), sr); i = sf.info(r["accepted_audio"]); self.assertEqual((i.samplerate, i.channels, r["handoff_status"], r["reason"]), (H.SR, 1, "ACCEPT_PREPARED", "")); self.assertLessEqual(abs(i.frames / H.SR - n / sr), 1 / H.SR)
    def test_only_loudness_changes(self):
        x = np.full(3 * H.SR, .5); y = sf.read(self.go(x)["accepted_audio"])[0]; self.assertLessEqual(y.max(), .5001); self.assertLess(y[int(.95 * H.SR)], .5); self.assertTrue(np.allclose(y[int(1.1 * H.SR):], .5, atol=1e-3))
    def test_opposite_channels_do_not_cancel(self): x = np.full(3 * H.SR, .5); self.assertGreater(np.abs(sf.read(self.go(np.c_[x, -x])["accepted_audio"])[0]).max(), .4)
    def test_the_next_part_fails(self):
        def broken(x): raise RuntimeError("no")
        r = self.go(np.full(3 * H.SR, .5), reader=broken); self.assertEqual(r["handoff_status"], "ACCEPT_UNCHANGED"); self.assertTrue(r["warnings"]); self.assertTrue(np.allclose(sf.read(r["accepted_audio"])[0], .5, atol=1e-3))
    def test_the_inside_check_fails(self): self.listen.side_effect = RuntimeError; self.assertEqual(self.go(np.full(3 * H.SR, .5))["handoff_status"], "ACCEPT_UNCHANGED")
    def test_an_old_result_is_never_kept(self):
        self.go(np.full(3 * H.SR, .5)); r = self.go(np.zeros(3 * H.SR)); self.assertEqual(r["handoff_status"], "RERECORD_REQUIRED"); self.assertFalse((self.d / "o/accepted.wav").exists())
    def test_refusals(self):
        (self.d / "a.wav").write_bytes(b"no sound"); self.assertEqual(H.prepare(self.d / "a.wav", self.d / "o")["handoff_status"], "TECHNICAL_FAILURE")
        self.assertEqual(H.prepare(self.d / "gone.wav", self.d / "o")["handoff_status"], "TECHNICAL_FAILURE")
        for x in (np.zeros(3 * H.SR), np.full(H.SR, .5), np.full(21 * H.SR, .2)): self.assertEqual(self.go(x)["handoff_status"], "RERECORD_REQUIRED")
        self.listen.side_effect = lambda x: heard(talking=.99); self.assertIn("talking", self.go(np.full(3 * H.SR, .2))["message"])
        self.listen.side_effect = lambda x: heard(NOTES[:1]); r = self.go(np.full(3 * H.SR, .2)); self.assertIsNone(r["accepted_audio"]); json.loads((self.d / "o/component1_report.json").read_text())
    def test_the_demo_connector_never_stops_the_demo(self):
        import importlib.util
        q = importlib.util.spec_from_file_location("connector", Path(__file__).resolve().parents[1] / "integration/bpdr.py"); m = importlib.util.module_from_spec(q); q.loader.exec_module(m)
        for x in (np.zeros(3 * H.SR), np.full(H.SR // 4, .5), np.full(21 * H.SR, .2)):
            sf.write(self.d / "a.wav", x, H.SR); r = m.predict(self.d / "a.wav", self.d / "run"); self.assertEqual(sf.info(r["accepted_audio"]).frames, len(x)); self.assertTrue(r["reason"]); self.assertTrue(np.allclose(sf.read(r["accepted_audio"])[0], x, atol=1e-3)); json.dumps(r)
        (self.d / "a.wav").write_bytes(b"no")
        with self.assertRaises(ValueError): m.predict(self.d / "a.wav", self.d / "run")
    def test_warnings(self):
        self.assertIn("quiet", self.go(np.full(3 * H.SR, .02))["warnings"][0]); x = np.clip(3 * np.sin(np.arange(3 * H.SR) / 20), -1, 1); self.assertIn("too loud", self.go(x)["warnings"][0])

class Page(unittest.TestCase):
    def setUp(self):
        from starlette.testclient import TestClient
        import component1.app as A
        self.t = tempfile.TemporaryDirectory(); self.addCleanup(self.t.cleanup); self.A = A; self.keep = Path(self.t.name) / "r"; self.p = mock.patch.object(A, "KEEP", self.keep); self.p.start(); self.addCleanup(self.p.stop)
        m = mock.patch.object(A, "prepare", side_effect=lambda s, f: H.prepare(s, f, reacts)); m.start(); self.addCleanup(m.stop); q = mock.patch.object(H, "listen", side_effect=lambda x: heard()); q.start(); self.addCleanup(q.stop); self.web = TestClient(A.app); f = Path(self.t.name) / "x.wav"; sf.write(f, np.full(3 * H.SR, .5), H.SR); self.raw = f.read_bytes()
    def test_record_play_delete(self):
        self.assertEqual(self.web.get("/").status_code, 200); j = self.web.post("/api/record", content=self.raw).json(); self.assertTrue(j["ready"])
        for n in ("input", "accepted"): self.assertEqual(self.web.get(f"/api/{j['id']}/{n}.wav").content[:4], b"RIFF")
        self.assertEqual(self.web.get(f"/api/{j['id']}/secret.wav").status_code, 404); self.web.delete(f"/api/{j['id']}"); self.assertFalse((self.keep / j["id"]).exists()); self.assertEqual(self.web.get(f"/api/{j['id']}/input.wav").status_code, 404)
    def test_bad_input_leaves_nothing_behind(self):
        self.assertEqual(self.web.post("/api/record", content=b"hello").status_code, 400); f = Path(self.t.name) / "s.wav"; sf.write(f, np.zeros(3 * H.SR), H.SR); j = self.web.post("/api/record", content=f.read_bytes()).json(); self.assertFalse(j["ready"]); self.assertEqual([p for p in self.keep.iterdir() if p.is_dir()], [])
        with mock.patch.object(self.A, "MOST", 10): self.assertEqual(self.web.post("/api/record", content=self.raw).status_code, 413)
    def test_only_this_computer(self): self.assertEqual(self.web.get("/", headers={"host": "example.com"}).status_code, 400)

class Real(unittest.TestCase):
    def test_a_made_tune_goes_through_the_real_melody_part(self):
        try: H._next_part()
        except ImportError: self.skipTest("the melody part is not here")
        x = np.concatenate([[0.] * 5000] + [sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * k * np.arange(11025) / H.SR) / k for k in range(1, 9)) * .1 * np.minimum(1, np.minimum(np.arange(11025), np.arange(11025)[::-1]) / 500) for m in (57, 60, 62, 64, 62, 60)] + [[0.] * 5000])
        with tempfile.TemporaryDirectory() as d: sf.write(Path(d) / "a.wav", x, H.SR); r = H.prepare(Path(d) / "a.wav", d + "/o"); self.assertIn(r["handoff_status"], ("ACCEPT_PREPARED", "ACCEPT_UNCHANGED"), r["message"]); self.assertEqual(sf.info(r["accepted_audio"]).frames, len(x)); self.assertFalse([w for w in r["warnings"] if "nothing was changed" in w])
if __name__ == "__main__": unittest.main()
