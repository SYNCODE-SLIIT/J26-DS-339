import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import voice_package as V

def tune(n, step=.5, at=0.): return [dict(on=at + i * step, off=at + (i + .9) * step, midi=60 + i % 5) for i in range(n)]

class VoicePackage(unittest.TestCase):
    def test_quiet_singing_is_made_louder_for_game(self):
        import soundfile as sf; got = []
        def look(p, s): got.append(float(np.abs(sf.read(p)[0]).max())); return []
        x = np.sin(np.arange(16000 * 3) * .1) * .01
        with mock.patch.object(V.game_notes, "notes", side_effect=look): V.louder(x, 16000, float(np.abs(x).max()))
        self.assertAlmostEqual(got[0], .5, delta=.001)
    def test_refuses_only_when_very_sure_of_talking(self):
        def k(sp, h, si): c = dict(speech=sp, humming=h, singing=si); b = max(c, key=c.get); q = V.heard(dict(kind=b, sure=c[b], chance=c)); return q["kind"], q["maybe_talking"], q["sure"]
        self.assertEqual(k(.96, .01, .03), ("speech", False, .96)); self.assertEqual(k(.95, .02, .03)[0], "speech"); self.assertEqual(k(.94, .02, .04), ("singing", True, .04)); self.assertEqual(k(.5, .4, .1), ("humming", True, .4)); self.assertEqual(k(.36, .04, .6), ("singing", True, .6)); self.assertEqual(k(.34, .06, .6), ("singing", False, .6)); self.assertEqual(V.heard(dict(kind=None, sure=0., chance={}))["kind"], None)
    def test_always_sixteen_bars(self):
      for n, first, bpm in [(16, 0., 120), (32, 0., 120), (13, .31, 97), (90, 0., 120), (5, .2, 60), (20, 3., 150)]:
        g = V.to_bars(tune(n, at=first), bpm, first); step = 60 / bpm
        assert len(g["beats"]) == 64 and sorted({b["bar_number"] for b in g["beats"]}) == list(range(16)); assert g["notes"] and all(x["onset_s"] >= 0 and x["duration_s"] > 0 and x["onset_s"] + x["duration_s"] <= 64 * step + 1e-3 for x in g["notes"])
        assert V.problems(dict(planner=g, tempo=dict(bpm=bpm))) == []; assert g["repeated"] == (g["sung_bars"] < 16)

    def test_repeats_are_marked_and_equal(self):
        g = V.to_bars(tune(16), 120, 0.); assert g["sung_bars"] == 4; one = [n for n in g["notes"] if n["copy"] == 0]; assert len(one) == 16 and len(g["notes"]) == 64
        for k in (1, 2, 3): assert [(n["pitch_midi"], round(n["onset_s"] - 8 * k, 3)) for n in g["notes"] if n["copy"] == k] == [(n["pitch_midi"], round(n["onset_s"], 3)) for n in one]

    def test_no_note_is_lost_before_the_first_beat(self):
        g = V.to_bars(tune(6, at=.1), 120, 1.6); assert {n["source_note"] for n in g["notes"]} == set(range(6)) and g["starts_at_s"] <= .1 + .125

    def test_empty_take(self): assert V.to_bars([], 120, 0.) is None and V.problems(dict(planner=None))

    def test_silence_is_refused_without_made_up_values(self):
        tmp_path = Path(tempfile.mkdtemp())
        import soundfile as sf
        p = tmp_path / "quiet.wav"; sf.write(p, np.zeros(22050 * 4), 22050); r = V.make(p); assert r["status"] == "rejected" and r["planner"] is None and "key" not in r and "tempo" not in r

    def test_a_clear_tune_gives_a_full_package(self):
        tmp_path = Path(tempfile.mkdtemp())
        import soundfile as sf
        sr = 22050; x = []
        for m in [60, 62, 64, 65, 67, 67, 69, 67, 65, 64, 62, 60, 64, 67, 64, 60]: t = np.arange(int(.5 * sr)) / sr; e = np.minimum(1, np.minimum(t / .03, (.5 - t) / .08)).clip(0); f = 440 * 2 ** ((m - 69) / 12); x.append(.2 * e * sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 6)))
        p = tmp_path / "tune.wav"; sf.write(p, np.concatenate(x), sr); r = V.make(p, "pop"); json.dumps(r); assert r["status"] in ("ready", "needs_tune") and r["checks"] == [] and r["genre"]["source"] == "user" and r["key"]["source"] == "estimated" and r["planner"]["notes"]

    def test_five_bars_become_four(self):
        g = V.to_bars(tune(20), 120, 0.); assert g["sung_bars"] == 4 and g["bars_cut"] == 1 and max(n["copy"] for n in g["notes"]) == 3

    def _wave(self):
        import soundfile as sf
        sr = 22050; x = []
        for m in [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 60]: t = np.arange(int(.5 * sr)) / sr; e = np.minimum(1, np.minimum(t / .03, (.5 - t) / .08)).clip(0); f = 440 * 2 ** ((m - 69) / 12); x.append(.2 * e * sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 6)))
        p = Path(tempfile.mkdtemp()) / "a.wav"; sf.write(p, np.concatenate(x), sr); return p

    def test_singing_goes_to_game_and_humming_to_us(self):
        from unittest import mock
        p = self._wave(); G = [[i * .5, i * .5 + .45, 60. + i % 5] for i in range(12)]
        with mock.patch.object(V.game_notes, "notes", return_value=G) as g:
            a = V.make(p, kind_from_user="singing"); self.assertEqual(g.call_count, 1); self.assertEqual(a["notes_from"], V.game_notes.NAME); self.assertEqual(len(a["notes"]), 12)
            for k in ("humming", "speech"): b = V.make(p, kind_from_user=k); self.assertEqual(b["notes_from"], V.OURS)
            self.assertEqual(b["status"], "needs_tune"); self.assertEqual(g.call_count, 1)

    def test_without_game_our_finder_answers_and_says_so(self):
        from unittest import mock
        with mock.patch.object(V.game_notes, "PY", []):
            V.game_notes.close(); r = V.make(self._wave(), kind_from_user="singing")
        self.assertEqual(r["notes_from"], V.OURS); self.assertTrue(any("GAME could not be used" in w for w in r["warnings"]))

if __name__ == "__main__": unittest.main()
