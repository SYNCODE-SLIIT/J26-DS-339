import unittest

import numpy as np
import torch

from bpdr_sts import one_tune as O, one_tune_data as D


def tune(n=16, seed=0):
    r = np.random.default_rng(seed); on = np.cumsum(r.choice([2, 4], n)) - 2; midi = 60 + r.choice([0, 2, 4, 5, 7, 9], n); return dict(on=on, off=on + 2, midi=midi, bpm=100.0, metre=(4, 4), key=(0, 0))


class OneTuneTests(unittest.TestCase):
    def test_answer_does_not_see_itself_or_later_notes(self):
        for s in ("split", "mixed"):
            m = O.OneTune(O.Config(streams=s)).eval(); b = D.collate([D.ready(tune(), np.random.default_rng(0))]); h = m.encode(b["tim"], b["pit"], b["clue"], b["pad"]); out = lambda n, a, l: m.decode(h, b["pit"], b["clue"], b["pad"], *O.shift(n, a, l, b["first"]))
            x = out(b["note"], b["act"], b["length"]); n, l = b["note"].clone(), b["length"].clone(); n[0, 7:] = (n[0, 7:] + 3) % O.NP; l[0, 7:] = (l[0, 7:] + 5) % O.NL; y = out(n, b["act"], l)
            for p, q in zip(x, y): self.assertTrue(torch.allclose(p[:, :8], q[:, :8], atol=1e-5)); self.assertFalse(torch.allclose(p[:, 8:], q[:, 8:], atol=1e-3))

    def test_same_size_with_and_without_split_streams(self):
        a, b = (sum(p.numel() for p in O.OneTune(O.Config(streams=s)).parameters()) for s in ("split", "mixed")); self.assertLess(abs(a - b) / a, .05)

    def test_key_of_the_hum_does_not_matter(self):
        T = tune(); r = lambda up: D.example(T["on"] * .15, T["off"] * .15, 100.0 * T["midi"] + up, O.HUM, np.arange(16), T); a, b = r(0), r(500); np.testing.assert_allclose(a["pit"], b["pit"], atol=1e-5); np.testing.assert_array_equal(a["note"], b["note"]); self.assertEqual(a["key"], b["key"])

    def test_answers_give_back_the_tune(self):
        rng = np.random.default_rng(3)
        for i in range(60):
            T = tune(seed=i); e = D.ready(T, rng); np.testing.assert_array_equal(np.diff(e["note"]), np.diff(T["midi"])); np.testing.assert_array_equal(e["length"][:-1] + 1, np.diff(T["on"])); q = D.messy_hum(T, rng, 1.0)
            if q is None: continue
            self.assertTrue(np.isfinite(q["tim"]).all() and np.isfinite(q["pit"]).all()); self.assertNotEqual(q["act"][0], O.JOIN)
            z = D.speech_only(T, rng); self.assertEqual(float(np.abs(z["pit"]).sum()), 0.0)

    def test_split_shares_no_song_and_keeps_sealed_people_out(self):
        t = D.load_tunes(); s = D.split_songs(t); self.assertFalse(set(s["train"]) & set(s["dev"]) or set(s["train"]) & set(s["test"]) or set(s["dev"]) & set(s["test"])); h = D.real_hums(t, s["train"][:40]); self.assertTrue(h and all(k[:3] in D.SINGERS and k.split("_")[1] in s["train"] for k, _ in h))

    def test_copies_of_test_songs_are_removed_in_any_key(self):
        a = np.random.default_rng(1).integers(55, 75, 30); b = np.random.default_rng(2).integers(55, 75, 30); keep, gone = D.without_copies({"x_0": dict(midi=a + 5), "x_1": dict(midi=b), "y_0": dict(midi=b + 1)}, {"t": dict(midi=a)}); self.assertEqual((list(keep), gone), (["y_0"], ["x"]))

    def test_rule_opinion_follows_the_hum_into_any_key(self):
        c = np.array([48, 50, 52, 53, 55, 53, 52, 50, 48]) * 100.0 - 6900; on = np.arange(9) * .5; a, b = O.hints(c, on, on + .4), O.hints(c + 500, on, on + .4); np.testing.assert_allclose(a, b, atol=.02); self.assertEqual((int(a[0, 3:].argmax()) + int(O.middle(c) / 100) + 69) % 12, 0)

    def test_answer_does_not_depend_on_which_side_of_a_semitone_the_hum_is(self):
        T = tune(24, 5); D.HINTS = True
        try: a, b = (D.example(T["on"] * .15, T["off"] * .15, 100.0 * T["midi"] - 6900 + o, O.HUM, np.arange(24), T) for o in (44, 56))
        finally: D.HINTS = False
        for e in (a, b): self.assertTrue((np.round(e["pit"][:, 7] * 6) + O.HALF == e["note"]).mean() > .9); 
        np.testing.assert_array_equal(np.diff(a["note"]), np.diff(b["note"])); self.assertEqual((a["key"] - a["note"][0]) % 12, (b["key"] - b["note"][0]) % 12)

    def test_write_runs_for_every_clue(self):
        m = O.OneTune(); e = D.ready(tune(), np.random.default_rng(0))
        for c in (O.NONE, O.HUM, O.EXACT): r = O.write(m, e["tim"], e["pit"], c, 3, .8); self.assertEqual((len(r), len(r[0]["note"])), (3, 16))


if __name__ == "__main__":
    unittest.main()
