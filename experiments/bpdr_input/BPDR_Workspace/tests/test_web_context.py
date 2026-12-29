"""The musical setting through the real server: capture, trimming, the home-note question, tapping and the team's chord models."""
import io
import json
import unittest

import numpy as np
import soundfile as sf
from starlette.testclient import TestClient

from bpdr_input.studio import evidence as E
from bpdr_input.web import sessions
from bpdr_input.web.app import app

SCALE = [60, 62, 64, 65, 67, 67, 69, 67, 65, 64, 62, 64, 60, 60, 67, 60]


def take(lead_s=0.0, up=0, tune=SCALE):
    parts = [np.zeros(int(lead_s * E.SR))]
    for p in tune:
        t = np.arange(int(.45 * E.SR)) / E.SR; f = 440 * 2 ** ((p + up - 69) / 12); w = np.minimum(1, np.minimum(t, t[::-1]) / .03)
        parts += [.35 * w * (np.sin(2 * np.pi * f * t) + .25 * np.sin(4 * np.pi * f * t)), np.zeros(int(.05 * E.SR))]
    b = io.BytesIO(); sf.write(b, np.concatenate(parts).astype(np.float32), E.SR, format="WAV", subtype="PCM_16"); return b.getvalue()


class ContextServiceTests(unittest.TestCase):
    def setUp(self):
        self.c = TestClient(app); self.sids = []

    def tearDown(self):
        for s in self.sids:
            sessions.delete_session(s)

    def run_take(self, wav, capture=None):
        sid = self.c.post("/api/sessions", json={"consent": True}).json()["session_id"]; self.sids.append(sid)
        self.c.post(f"/api/sessions/{sid}/audio", files={"file": ("t.wav", wav, "audio/wav")})
        r = self.c.post(f"/api/sessions/{sid}/analyze", json={"intent": "sung", "capture": capture}); self.assertEqual(r.status_code, 200, r.text)
        return f"/api/sessions/{sid}"

    def test_captured_minor_key_with_leading_silence_reaches_chords_and_the_package(self):
        u = self.run_take(take(lead_s=2.0), {"tonic_pc": 9, "mode": "minor", "tempo_bpm": 120, "metre": 4, "first_beat_s": 2.0, "genre": "folk"})
        x = self.c.get(u + "/context").json(); cut = self.c.get(u + "/verdict").json()["phrase_selection"]["start_s"]
        self.assertGreater(cut, 1.0); self.assertAlmostEqual(x["first_beat_s"]["value"], 2.0 - cut, places=2)
        self.assertEqual((x["tonic_pc"]["source"], x["bars_available"]["value"], x["key_question"]["needed"]), ("captured", 4, False))
        r = self.c.post(u + "/chords"); self.assertEqual(r.status_code, 200, r.text); r = r.json()
        self.assertEqual(len(r["chords"]), 16); self.assertAlmostEqual(r["chords"][0]["start_s"], 2.0 - cut, places=2)
        self.assertEqual(self.c.get(r["audio_url"]).status_code, 200)
        h = self.c.get(u + "/handoff").json(); side = h["sidecar"]
        self.assertEqual((h["schema"], side["musical_context"]["genre"]["value"], side["versions"]["repaired"]), ("bpdr_studio_handoff/0.4", "folk", None))
        self.assertEqual(side["versions"]["as_sung"]["sha256"], h["accepted_sha256"]); self.assertEqual(h["chords"]["made_from_sha256"], h["accepted_sha256"])

    def test_unknown_beat_gives_no_chords_until_tapped(self):
        u = self.run_take(take(tune=[60, 64, 67, 60]))      # too few notes to guess a beat
        x = self.c.get(u + "/context").json(); self.assertEqual(x["missing_for_chords"], ["tempo_bpm", "first_beat_s"]); self.assertEqual(x["tonic_pc"]["source"], "estimated")
        self.assertFalse(x["key_question"]["needed"]); self.assertIsNotNone(x["key_clips"])      # offered, never forced
        r = self.c.post(u + "/chords"); self.assertEqual((r.status_code, r.json()["missing"]), (409, ["tempo_bpm", "first_beat_s"]))
        self.assertEqual(self.c.post(u + "/context", json={"taps_s": [0, 1, 2]}).status_code, 422)
        x = self.c.post(u + "/context", json={"taps_s": [.5 * i for i in range(12)]}).json()
        self.assertEqual((x["tempo_bpm"]["source"], x["missing_for_chords"]), ("user", [])); self.assertEqual(self.c.post(u + "/chords").status_code, 200)

    def test_home_chord_that_does_not_fit_asks_and_answers_clear_old_chords(self):
        u = self.run_take(take(), {"tonic_pc": 6, "mode": "major", "tempo_bpm": 120, "metre": 4, "first_beat_s": 0})
        x = self.c.get(u + "/context").json(); self.assertEqual(x["key_question"]["reason"], "conflict")
        for k in ("optA", "optB"):
            self.assertEqual(self.c.get(x["key_clips"][k]).status_code, 200)
        self.assertEqual(self.c.post(u + "/chords").status_code, 200)
        for bad in ({"key_choice": "x"}, {"key_choice": None}, {}, {"tonic_pc": 1}, {"key_choice": "optA", "genre": "pop"}, {"genre": "zz"}):
            self.assertEqual(self.c.post(u + "/context", json=bad).status_code, 422, bad)
        x = self.c.post(u + "/context", json={"key_choice": "optB"}).json(); self.assertEqual(x["tonic_pc"], {"value": 0, "source": "user", "confidence": None})
        self.assertIsNone(self.c.get(u + "/handoff").json()["chords"])

    def test_second_take_in_a_session_does_not_keep_the_first_chords(self):
        u = self.run_take(take(), {"tonic_pc": 0, "mode": "major", "tempo_bpm": 120, "metre": 4, "first_beat_s": 0})
        self.assertEqual(self.c.post(u + "/chords").status_code, 200)
        self.c.post(u + "/audio", files={"file": ("t2.wav", take(up=2), "audio/wav")}); self.assertEqual(self.c.get(u + "/context").status_code, 400)
        self.assertEqual(self.c.post(u + "/analyze", json={"intent": "sung"}).status_code, 200)
        h = self.c.get(u + "/handoff").json(); self.assertIsNone(h["chords"]); self.assertEqual(h["musical_context"]["tempo_bpm"]["source"], "estimated")

    def test_free_singing_gets_a_marked_beat_guess_and_chords(self):
        u = self.run_take(take()); x = self.c.get(u + "/context").json()
        self.assertEqual((x["tempo_bpm"]["source"], x["first_beat_s"]["source"], x["missing_for_chords"], x["tune_warning"]), ("estimated", "estimated", [], None)); self.assertAlmostEqual(x["tempo_bpm"]["value"], 120, delta=3)
        self.assertEqual(self.c.post(u + "/chords").status_code, 200)

    def test_one_held_note_is_accepted_with_a_warning(self):
        u = self.run_take(take(tune=[50] * 12)); self.assertIn("one note", self.c.get(u + "/verdict").json()["tune_warning"])

    def test_bad_capture_and_missing_take_are_refused(self):
        sid = self.c.post("/api/sessions", json={"consent": True}).json()["session_id"]; self.sids.append(sid); u = f"/api/sessions/{sid}"
        self.assertEqual(self.c.get(u + "/context").status_code, 400); self.assertEqual(self.c.post(u + "/chords").status_code, 400)
        self.c.post(u + "/audio", files={"file": ("t.wav", take(), "audio/wav")})
        self.assertEqual(self.c.post(u + "/analyze", json={"capture": {"tempo_bpm": 9}}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
