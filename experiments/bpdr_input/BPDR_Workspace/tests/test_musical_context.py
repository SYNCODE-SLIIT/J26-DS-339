import unittest
from unittest import mock

import numpy as np

from bpdr_input.studio import chord_preview as P, musical_context as M


def tune(pitches, start=0.0, step=0.5):
    return [{"pitch_midi": p, "onset_s": start + i * step, "duration_s": step * .9} for i, p in enumerate(pitches)]


C_MAJOR = [60, 62, 64, 65, 67, 67, 69, 67, 65, 64, 62, 64, 60, 60, 67, 60]


class ContextTests(unittest.TestCase):
    def test_unknown_values_stay_unknown(self):
        c = M.build(tune(C_MAJOR), {})
        for k in ("tempo_bpm", "first_beat_s", "metre", "genre", "bars_available"):
            self.assertEqual(c[k], {"value": None, "source": "unknown", "confidence": None})
        self.assertEqual(M.missing_for_chords(c), ["tempo_bpm", "first_beat_s"])
        with self.assertRaises(ValueError):
            P.harmonize_take(tune(C_MAJOR), c)

    def test_clear_tune_needs_no_question_and_one_note_does(self):
        c = M.build(tune(C_MAJOR), {})
        self.assertEqual((c["tonic_pc"]["value"], c["mode"]["value"], c["tonic_pc"]["source"]), (0, "major", "estimated"))
        self.assertFalse(c["key_question"]["needed"])
        self.assertEqual(M.build(tune([60]), {})["key_question"]["reason"], "unsure")

    def test_silence_gives_no_key(self):
        c = M.build([], {})
        self.assertIsNone(c["tonic_pc"]["value"]); self.assertFalse(c["key_question"]["needed"]); self.assertEqual(c["key_candidates"], [])

    def test_captured_key_that_disagrees_asks_and_the_answer_wins(self):
        c = M.build(tune(C_MAJOR), {"tonic_pc": 6, "mode": "major"})
        self.assertEqual((c["key_question"]["reason"], c["tonic_pc"]["source"]), ("conflict", "captured"))
        self.assertEqual(M.answer_key(c, "skip")["tonic_pc"], {"value": 6, "source": "captured", "confidence": None})
        self.assertEqual(M.answer_key(c, "optB")["tonic_pc"], {"value": 0, "source": "user", "confidence": None})

    def test_relative_minor_is_not_a_conflict(self):
        self.assertFalse(M.build(tune(C_MAJOR), {"tonic_pc": 9, "mode": "minor"})["key_question"]["needed"])

    def test_cut_silence_moves_the_first_beat(self):
        c = M.build(tune(C_MAJOR), {"tempo_bpm": 120, "first_beat_s": 1.5}, offset_s=1.5)
        self.assertEqual((c["first_beat_s"]["value"], c["bars_available"]["value"]), (0.0, 4))

    def test_bar_lines_with_pickup_and_late_start(self):
        self.assertAlmostEqual(M.bar_layout(tune(C_MAJOR, start=.9), 120, 1.0)["bar_line_s"], 1.0)      # a little early is still beat 1
        self.assertAlmostEqual(M.bar_layout(tune(C_MAJOR, start=.5), 120, 1.0)["bar_line_s"], -1.0)     # a one-beat pickup keeps its own bar
        self.assertAlmostEqual(M.bar_layout(tune(C_MAJOR, start=.1), 120, -4.0)["bar_line_s"], 0.0)     # trimmed: whole bars are added back

    def test_chords_get_relative_major_and_return_on_the_singers_time(self):
        seen = {}
        def fake(notes, bpm, tonic, genre):
            seen.update(notes=notes, tonic=tonic, genre=genre)
            return {"chords": [{"start_s": i * .5, "end_s": i * .5 + .5, "label": "C:maj", "midi": [48]} for i in range(64)], "duration_s": 32.0, "models": {}, "note": "x"}
        c = M.build(tune(C_MAJOR, start=.8), {"tonic_pc": 9, "mode": "minor", "tempo_bpm": 120, "first_beat_s": .8})
        with mock.patch.object(P.chords, "harmonize", fake):
            r = P.harmonize_take(tune(C_MAJOR, start=.8), c)
        self.assertEqual((seen["tonic"], seen["genre"]), (0, "UNK"))
        self.assertAlmostEqual(seen["notes"][0]["onset_s"], 0.0); self.assertAlmostEqual(r["chords"][0]["start_s"], .8); self.assertEqual(len(r["chords"]), 16)

    def test_late_last_note_never_adds_an_empty_bar(self):
        for bpm in (72, 75, 88, 97, 100, 113, 125, 133.3):
            for bars in (1, 2, 3, 4, 5, 7, 8):
                beat = 60 / bpm; first = .3137; seen = {}
                n = [{"pitch_midi": 60, "onset_s": first + i * beat, "duration_s": beat * (1.2 if i == 4 * bars - 1 else .9)} for i in range(4 * bars)]
                c = M.build(n, {"tonic_pc": 0, "mode": "major", "tempo_bpm": bpm, "first_beat_s": first})
                def fake(notes, b, *_):
                    seen["second"] = [t["onset_s"] for t in P.chords._tile_to_sixteen_bars(notes, b)[0]][len(notes)]
                    return {"chords": [{"start_s": 0, "end_s": 1, "label": "C:maj", "midi": [48]}], "duration_s": 64 * beat, "models": {}, "note": ""}
                with mock.patch.object(P.chords, "harmonize", fake):
                    P.harmonize_take(n, c)
                self.assertAlmostEqual(seen["second"], 4 * bars * beat, places=3, msg=(bpm, bars))

    def test_no_chord_label_is_silent(self):
        self.assertEqual(P.chords.label_to_midi("N"), [])

    def test_taps(self):
        g = M.beats_from_taps([.5 + .6 * i + d for i, d in enumerate([0, .02, -.02, .01, 0, -.01, .02, 0])])
        self.assertAlmostEqual(g["tempo_bpm"], 100, delta=1); self.assertAlmostEqual(g["first_beat_s"], .5, delta=.03)
        for bad in ([1, 2, 3], [0, .5, 1, 1.5, 3, 3.5, 4, 4.5], "x", [0, .5, 1, 1.5, 2, 2.5, 3, None], [True] * 8):
            with self.assertRaises(ValueError):
                M.beats_from_taps(bad)

    def test_bad_capture_is_refused(self):
        for bad in ({"tempo_bpm": 5}, {"tempo_bpm": float("nan")}, {"tonic_pc": 3}, {"tonic_pc": 12, "mode": "major"}, {"tonic_pc": True, "mode": "major"},
                    {"metre": 3}, {"genre": "x"}, {"first_beat_s": "1"}, {"key": 1}, [1]):
            with self.assertRaises(ValueError):
                M.parse_capture(bad)


if __name__ == "__main__":
    unittest.main()
