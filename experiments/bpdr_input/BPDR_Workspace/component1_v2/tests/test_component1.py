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

class Chain(unittest.TestCase):
    """2.6: only when a version is asked for by name"""
    def test_a_note_at_the_edge_and_times_stay(self):
        from component1.engine import hum_reader, voice_kind
        t = np.arange(3 * H.SR) / H.SR; f = np.select([t < 1, t < 2], [220., 247.], 277.); x = .3 * sum(np.sin(k * 2 * np.pi * np.cumsum(f) / H.SR) / k for k in range(1, 8))
        with mock.patch.object(hum_reader, "with_pitch", return_value=[dict(on=a + H.LEAD, off=a + H.LEAD + .9, cents=100. * (m - 69)) for a, m in ((-.02, 57), (1., 59), (2., 61))]): r = H.listen(x, "sung")
        self.assertTrue(np.allclose(r["notes"][:, 0], [0, 1, 2])); self.assertTrue(np.allclose(r["notes"][:, 1], [.88, .9, .9])); self.assertGreaterEqual(min(r["times"]), 0); self.assertLess(max(r["times"]), 3.01)


class Choose(unittest.TestCase):
    """the note chooser: only for humming, never in the way"""
    def line(self): t = np.arange(0, 4, .01); m = np.repeat([57., 59., 60.45, 62., 57., 59., 61., 57.], 50); return t, 440 * 2 ** ((m - 69) / 12), np.ones(400, bool), np.full(400, -20.), np.c_[np.arange(8) * .5, np.full(8, .45), m[::50]]
    def test_time_stays_and_the_key_does_not_matter(self):
        from component1.engine.note_chooser import choose
        t, f, v, e, T = self.line(); A, k, c = choose(T, t, f, v, e); self.assertTrue(.2 <= c <= 1); U = T + [0, 0, 5.]; B, j, _ = choose(U, t, f * 2 ** (5 / 12), v, e); self.assertTrue((A[:, :2] == T[:, :2]).all()); self.assertTrue((A[~k] == T[~k]).all()); self.assertTrue(np.allclose(B[:, 2] - A[:, 2], 5, atol=1e-4)); self.assertLessEqual(np.abs(np.round(A[:, 2]) - np.round(T[:, 2])).max(), 2)
    def test_same_answer_as_the_training_program(self):
        p = Path(__file__).resolve().parents[2] / "bpdr_sts/results/chooser/check_final.npz"
        if not p.is_file(): self.skipTest("the training folder is not here")
        from component1.engine.note_chooser import choose
        with np.load(p) as z: self.assertTrue(np.allclose(choose(z["T"], z["t"], z["f"], z["v"], z["e"])[0], z["out"], atol=1e-5))
    def test_only_for_humming_and_a_failure_is_harmless(self):
        from component1.engine import hum_reader, note_chooser, voice_kind
        N = [dict(on=.1 + i, off=.9 + i, cents=100. * (57 + 2 * i - 69)) for i in range(3)]
        t = np.arange(3 * H.SR) / H.SR; f = np.select([t < 1, t < 2], [220., 247.], 277.); x = .3 * sum(np.sin(k * 2 * np.pi * np.cumsum(f) / H.SR) / k for k in range(1, 8)) * np.minimum(1, 20 * np.abs(np.sin(np.pi * t)))
        for kind, side, used, warned in (("singing", lambda T, *a: (T + [0, 0, 1.], T[:, 0] < 0, .8), "sung", False), ("singing", RuntimeError, "sung", False), ("humming", lambda T, *a: (T + [0, 0, 1.], T[:, 0] < 0, .8), "meant", False), ("humming", RuntimeError, "meant", True)):
            with mock.patch.object(voice_kind, "tell", return_value=dict(chance={**dict(speech=0., humming=.1, singing=.1), kind: .8})), mock.patch.object(hum_reader, "with_pitch", return_value=N), mock.patch.object(note_chooser, "choose", side_effect=side) as c: r = H.listen(x)
            self.assertEqual((r["used"], bool(r["warning"]), r["kind"], r["other"]), (used, warned, kind, 0 if side is RuntimeError else 3)); self.assertEqual(len(r["notes"]), 3); self.assertTrue(np.allclose(r["notes"][:, 2] - r["sung"], 1. if used == "meant" and not warned else 0.))

class Repair(unittest.TestCase):
    """a hummed line whose middle note is off pitch; the made-up reader hears it wrong until it is steady"""
    def setUp(self):
        t = np.arange(int(2.2 * H.SR)) / H.SR; m = np.select([(t >= .5) & (t < 1), (t >= 1) & (t < 1.5), (t >= 1.5) & (t < 2)], [57., 59. + .3 * np.sin(2 * np.pi * 3 * t), 61.], 57.); ph = 2 * np.pi * np.cumsum(440 * 2 ** ((m - 69) / 12)) / H.SR
        self.x = .3 * sum(np.sin(k * ph) / k for k in range(1, 9)) * ((t >= .5) & (t < 2)); self.T = np.array([[.5, .5, 57.], [1., .5, 59.1], [1.5, .5, 61.]]); self.k = np.zeros(3)
        self.good = np.array([[.5, .5, 57], [1., .5, 59], [1.5, .5, 61]]); self.bad = np.array([[.5, .5, 57], [1., .2, 59], [1.2, .3, 60], [1.5, .5, 61]])
    def test_steadies_only_the_misheard_note(self):
        from component1.repair import repair
        y, k, S, r, *_ = repair(self.x, self.T, lambda z: self.good if np.abs(z - self.x)[int(1.2 * H.SR)] > 1e-6 else self.bad, self.x, self.k, self.bad); self.assertEqual(S.tolist(), [False, True, False]); i = np.r_[: int(.95 * H.SR), int(1.55 * H.SR): len(y)]; self.assertEqual(len(y), len(self.x)); self.assertTrue(np.allclose(y[i], self.x[i], atol=1e-9))
    def test_people_hear_no_cut(self):
        from component1.repair import Voice, for_people
        S = np.array([False, True, False]); y = for_people(Voice(self.x, H.SR), self.x, self.T, S); lv = lambda z: np.sqrt(np.convolve(z ** 2, np.ones(441) / 441, "same")); i = slice(int(.55 * H.SR), int(1.95 * H.SR)); self.assertEqual(len(y), len(self.x)); self.assertGreater((lv(y)[i] / lv(self.x)[i]).min(), .5)
    def test_takes_it_back_when_it_does_not_help(self):
        from component1.repair import repair
        y, k, S, r, *_ = repair(self.x, self.T, lambda z: self.bad, self.x, self.k, self.bad); self.assertFalse(S.any()); self.assertIs(y, self.x)
    def test_leaves_unsure_and_right_notes(self):
        from component1.repair import repair
        T = self.T.copy(); T[1, 2] = 59.48; asked = []; self.assertFalse(repair(self.x, T, asked.append, self.x, self.k, self.bad)[2].any()); self.assertFalse(repair(self.x, self.T, asked.append, self.x, self.k, self.good)[2].any()); self.assertEqual(asked, [])

class HandOver(unittest.TestCase):
    def setUp(self): self.t = tempfile.TemporaryDirectory(); self.d = Path(self.t.name); self.addCleanup(self.t.cleanup); m = mock.patch.object(H, "listen", side_effect=lambda x, notes="": heard()); self.listen = m.start(); self.addCleanup(m.stop)
    def go(self, x, sr=H.SR, reader=reacts): sf.write(self.d / "a.wav", x, sr); return H.prepare(self.d / "a.wav", self.d / "o", reader)
    def test_length_rate_and_status(self):
        for sr in (16000, 22050, 44100, 48000):
            n = int(2.5 * sr) + 7; r = self.go(np.full((n, 2), .5), sr); i = sf.info(r["accepted_audio"]); self.assertEqual((i.samplerate, i.channels, r["handoff_status"], r["reason"]), (H.SR, 1, "ACCEPT_PREPARED", "")); self.assertLessEqual(abs(i.frames / H.SR - n / sr), 1 / H.SR)
    def test_only_loudness_changes(self):
        x = np.full(3 * H.SR, .5); y = sf.read(self.go(x)["accepted_audio"])[0]; self.assertLessEqual(y.max(), .5001); self.assertLess(y[int(.95 * H.SR)], .5); self.assertTrue(np.allclose(y[int(1.1 * H.SR): int((NOTES[-1, 0] + NOTES[-1, 1]) * H.SR)], .5, atol=1e-3))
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
        self.listen.side_effect = lambda x: heard(talking=.99); self.assertIn("talking", self.go(np.full(3 * H.SR, .2))["message"]); self.assertTrue(H.prepare(self.d / "a.wav", self.d / "o", reacts, sure=True)["accepted_audio"])
        self.listen.side_effect = lambda x: heard(NOTES[:1]); r = self.go(np.full(3 * H.SR, .2)); self.assertIsNone(r["accepted_audio"]); json.loads((self.d / "o/component1_report.json").read_text())
    def test_the_demo_connector_never_hands_on_the_plain_recording(self):
        import importlib.util
        q = importlib.util.spec_from_file_location("connector", Path(__file__).resolve().parents[1] / "integration/bpdr.py"); m = importlib.util.module_from_spec(q); q.loader.exec_module(m); real = H.prepare; O = self.d / "run/component1/accepted.wav"
        for x in (np.zeros(3 * H.SR), np.full(H.SR // 4, .5), np.full(21 * H.SR, .2)):
            sf.write(self.d / "a.wav", x, H.SR)
            with self.assertRaises(ValueError): m.predict(self.d / "a.wav", self.d / "run")
            self.assertFalse(O.exists())
        sf.write(self.d / "a.wav", np.full(3 * H.SR, .5), H.SR)
        with mock.patch("component1.prepare", side_effect=lambda s, f, **k: real(s, f, reacts, **k)):
            self.listen.side_effect = lambda x: heard(talking=.99); r = m.predict(self.d / "a.wav", self.d / "run"); self.assertEqual(r["handoff_status"], "ACCEPT_PREPARED"); json.dumps(r)
            self.listen.side_effect = RuntimeError
            with self.assertRaises(ValueError): m.predict(self.d / "a.wav", self.d / "run")
            self.assertFalse(O.exists())
        (self.d / "a.wav").write_bytes(b"no")
        with self.assertRaises(ValueError): m.predict(self.d / "a.wav", self.d / "run")
    def test_the_connector_passes_on_what_people_hear(self):
        import importlib.util
        q = importlib.util.spec_from_file_location("connector", Path(__file__).resolve().parents[1] / "integration/bpdr.py"); m = importlib.util.module_from_spec(q); q.loader.exec_module(m); x = np.full(3 * H.SR, .5); sf.write(self.d / "a.wav", x, H.SR); S = np.array([False, True, False])
        with mock.patch("component1.prepare", side_effect=lambda s, f, **k: H.prepare(s, f, lambda z: NOTES)), mock.patch("component1.repair.repair", side_effect=lambda x, T, rd, y, k, now: (y * .5, k * 0, S, now, None, None)), mock.patch("component1.repair.Voice"), mock.patch("component1.repair.for_people", side_effect=lambda V, x, T, S: x * .9): r = m.predict(self.d / "a.wav", self.d / "run")
        self.assertEqual(r["changes"], []); self.assertEqual(len(r["steadied"]), 1); self.assertTrue(r["pitch_changed"]); self.assertIn("held steady", r["forwarded_audio"]); self.assertAlmostEqual(sf.read(r["listening_audio"])[0].max(), .45, 2); self.assertAlmostEqual(sf.read(r["accepted_audio"])[0].max(), .25, 2)
    def test_warnings(self):
        self.assertIn("quiet", self.go(np.full(3 * H.SR, .02))["warnings"][0]); x = np.clip(3 * np.sin(np.arange(3 * H.SR) / 20), -1, 1); self.assertIn("too loud", self.go(x)["warnings"][0])

class Pauses(unittest.TestCase):
    def setUp(self):
        t = np.arange(4 * H.SR) / H.SR; hiss = .002 * np.random.default_rng(0).standard_normal(len(t)); self.on = (t > 1) & (t < 2.5); tone = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 6)) * .15; self.x = hiss + tone * self.on; self.t = t
    def test_silent_only_where_nobody_sings(self):
        from component1.pauses import quiet
        y = quiet(self.x, H.SR, np.zeros((0, 3))); self.assertEqual(len(y), len(self.x)); self.assertEqual(np.abs(y[: int(.8 * H.SR)]).max(), 0); self.assertEqual(np.abs(y[int(2.7 * H.SR):]).max(), 0); k = (self.t > 1) & (self.t < 2.5); self.assertTrue(np.allclose(y[k], self.x[k]))
    def test_a_note_we_heard_always_stays(self):
        from component1.pauses import quiet
        y = quiet(self.x, H.SR, np.array([[3.2, .3, 60.]])); k = (self.t > 3.2) & (self.t < 3.5); self.assertTrue(np.allclose(y[k], self.x[k])); z = np.zeros(H.SR) + 1e-4; self.assertTrue(np.array_equal(quiet(z, H.SR, np.zeros((0, 3))), z))
    def test_taken_back_when_the_reader_hears_less(self):
        N = np.array([[1.1, .4, 57.], [1.5, .4, 57.], [1.9, .4, 57.]]); worse = lambda z: N if np.abs(z[: H.SR // 2]).max() > 0 else N[:1]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(H, "listen", side_effect=lambda x, notes="": heard(N)): sf.write(Path(d) / "a.wav", self.x, H.SR); r = H.prepare(Path(d) / "a.wav", Path(d) / "o", worse); self.assertFalse(r["pauses"]["kept"]); self.assertGreater(np.abs(sf.read(r["accepted_audio"])[0][: H.SR // 2]).max(), 0)
    def test_few_notes_for_us_but_enough_for_the_next_part(self):
        N = np.array([[1.1, .4, 57.], [1.5, .4, 59.], [1.9, .4, 60.]])
        for T in (np.zeros((0, 3)), N[:1]):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(H, "listen", side_effect=lambda x, notes="": heard(T)):
                sf.write(Path(d) / "a.wav", self.x, H.SR); r = H.prepare(Path(d) / "a.wav", Path(d) / "o", lambda z: N); self.assertEqual((r["handoff_status"], r["reason"]), ("ACCEPT_PREPARED", "")); self.assertEqual(np.abs(sf.read(r["accepted_audio"])[0][: H.SR // 2]).max(), 0)
                self.assertGreater(np.abs(sf.read(r["listening_audio"])[0]).max(), .05); self.assertEqual(H.prepare(Path(d) / "a.wav", Path(d) / "o", lambda z: N[:2])["handoff_status"], "RERECORD_REQUIRED")
class Clean(unittest.TestCase):
    """background noise is taken out of the copy for people only"""
    def setUp(self):
        t = np.arange(int(.5 * H.SR)) / H.SR; e = np.minimum(1, np.minimum(t, .5 - t) * 40); q = np.zeros(int(.4 * H.SR)); self.T = np.array([[.4 + .9 * i, .5, m] for i, m in enumerate((57., 60., 62., 59.))]); self.x = np.concatenate([np.r_[q, sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * k * t) / k for k in range(1, 8)) * .15 * e] for m in self.T[:, 2]] + [q]); self.n = np.random.default_rng(0).normal(0, .01, len(self.x))
    def gap(self, x): return 20 * np.log10(np.sqrt(np.mean(x[int(1.05 * H.SR): int(1.2 * H.SR)] ** 2)) + 1e-9)
    def test_noise_goes_and_the_voice_stays(self):
        from component1.clean import clean
        y, how = clean(self.x + self.n, self.T); i = slice(int(.5 * H.SR), int(.8 * H.SR)); self.assertEqual((how, len(y)), ("cleaned", len(self.x))); self.assertGreater(self.gap(self.x + self.n) - self.gap(y), 10); self.assertLess(np.std(y[i] - self.x[i]), .25 * np.std(self.x[i]))
    def test_one_long_hum_is_never_taken_for_noise(self):
        from component1.clean import clean
        t = np.arange(5 * H.SR) / H.SR; x = .2 * np.sin(2 * np.pi * 220 * t) + .1 * np.sin(2 * np.pi * 440 * t)
        for T in (np.array([[0., 5., 57.]]), np.zeros((0, 3))): y, _ = clean(x, T); self.assertGreater(np.std(y[H.SR: 4 * H.SR]), .7 * np.std(x))
    def test_silence_and_very_short(self):
        from component1.clean import clean
        for n in (0, 100, 3 * H.SR): self.assertEqual(clean(np.zeros(n))[1], "left as it was")
    def test_the_handed_on_file_never_sees_it(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(H, "listen", side_effect=lambda x: heard(self.T)):
            sf.write(t + "/a.wav", self.x + self.n, H.SR); rd = lambda z: self.T; r = H.prepare(t + "/a.wav", t + "/o", rd); a = Path(r["accepted_audio"]).read_bytes(); self.assertEqual(r["noise"], "cleaned")
            with mock.patch("component1.clean.clean", side_effect=lambda x, T: (x, "failed: test")): q = H.prepare(t + "/a.wav", t + "/p", rd)
            self.assertEqual(a, Path(q["accepted_audio"]).read_bytes()); self.assertIn("noise", q["warnings"][0]); self.assertNotEqual(Path(r["listening_audio"]).read_bytes(), Path(q["listening_audio"]).read_bytes())

class Real(unittest.TestCase):
    def test_a_made_tune_goes_through_the_real_melody_part(self):
        try: H._next_part()
        except ImportError: self.skipTest("the melody part is not here")
        x = np.concatenate([[0.] * 5000] + [sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * k * np.arange(11025) / H.SR) / k for k in range(1, 9)) * .1 * np.minimum(1, np.minimum(np.arange(11025), np.arange(11025)[::-1]) / 500) for m in (57, 60, 62, 64, 62, 60)] + [[0.] * 5000])
        with tempfile.TemporaryDirectory() as d: sf.write(Path(d) / "a.wav", x, H.SR); r = H.prepare(Path(d) / "a.wav", d + "/o"); self.assertIn(r["handoff_status"], ("ACCEPT_PREPARED", "ACCEPT_UNCHANGED"), r["message"]); self.assertEqual(sf.info(r["accepted_audio"]).frames, len(x)); self.assertFalse([w for w in r["warnings"] if "nothing was changed" in w])
if __name__ == "__main__": unittest.main()
