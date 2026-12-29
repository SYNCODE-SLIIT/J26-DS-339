import json
import unittest

import numpy as np

from bpdr_sts import hum_tune as H


def hum(midis, dur=.4, gap=.08, dt=.01, off=0.0):
    """A clean hum as notes; off = how far out of tune, in cents."""
    return [dict(on=.3 + i * (dur + gap), off=.3 + i * (dur + gap) + dur, cents=100.0 * (m - 69) + off, db=-20.0) for i, m in enumerate(midis)]


def syl(n, phrase=lambda i: 0):
    return [dict(on=i * .3, off=i * .3 + .2, v0=i * .3 + .05, v1=i * .3 + .18, phrase=phrase(i)) for i in range(n)]


TUNE = [48, 48, 55, 55, 57, 57, 55, 53, 53, 52, 52, 50, 50, 48]


class ReadHum(unittest.TestCase):
    def test_a_good_hum_is_kept_in_all_versions(self):
        for off in (0, 40, -35):
            r = H.read_hum(hum(TUNE, off=off))
            for k in H.KINDS:
                self.assertEqual(np.diff([n["midi"] for n in r["versions"][k]]).tolist(), np.diff(TUNE).tolist(), (k, off))

    def test_song_version_is_in_key_and_on_the_beat_without_overlap(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            h = hum(TUNE); [n.update(cents=n["cents"] + rng.normal(0, 60), on=n["on"] + rng.uniform(-.05, .05)) for n in h]; r = H.read_hum(h); sc = H.MAJOR if r["mode"] == "major" else H.MINOR
            for n in r["versions"]["song"]:
                self.assertIn((n["midi"] - r["key_pc"]) % 12, sc); self.assertAlmostEqual(n["beat"] * 2 % 1, 0)
            for v in r["versions"].values():
                self.assertGreaterEqual(v[0]["beat"], -.11); self.assertTrue(all(n["beats"] > .04 for n in v)); self.assertTrue(all(a["beat"] + a["beats"] <= b["beat"] + 1e-6 for a, b in zip(v, v[1:])))

    def test_key_can_be_fixed_and_keys_are_ranked(self):
        r = H.read_hum(hum(TUNE)); q = r["keys_ranked"]; self.assertEqual((len(q), q[0][:2]), (24, (r["key_pc"], r["mode"]))); self.assertAlmostEqual(sum(x[2] for x in q), 1, places=5); self.assertTrue(all(x[2] >= y[2] for x, y in zip(q, q[1:])))
        z = H.read_hum(hum(TUNE), (6, "major")); self.assertEqual((z["key_pc"], z["mode"]), (6, "major")); self.assertTrue(all((n["midi"] - 6) % 12 in H.MAJOR for n in z["versions"]["song"]))

    def test_guide_is_used_when_followed_and_dropped_when_not(self):
        N = hum([60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 64, 60], dur=.45, gap=.05); late = dict(key_pc=0, mode="major", tempo_bpm=118.0, first_beat_s=N[0]["on"] - .12); r = H.read_hum(N, guide=late)
        self.assertEqual((r["key_pc"], r["mode"], r["followed"]["key"], r["followed"]["beat"]), (0, "major", True, True)); self.assertAlmostEqual(r["tempo_bpm"], 120, delta=1.5); self.assertEqual(r["versions"]["song"][0]["beat"], 0)
        z = H.read_hum(N, guide=dict(late, key_pc=6)); self.assertFalse(z["followed"]["key"]); self.assertEqual((z["key_pc"], z["mode"]), (0, "major")); self.assertIsNone(H.read_hum(N)["followed"])

    def test_unusable_hums_say_so(self):
        for bad in (hum([50, 52]), hum([50] * 9), []):
            with self.assertRaises(H.HumError):
                H.read_hum(bad)

    def test_few_notes_still_work(self):
        self.assertEqual(len(H.read_hum(hum([48, 50, 52, 48]))["versions"]["song"]), 4)

    def test_slide_and_noise_are_not_notes(self):
        t = np.arange(0, 2, .01); f = np.where(t < .8, 130.8, 196.0); f[(t >= .76) & (t < .82)] = 160; v = (t > .1) & (t < 1.5); self.assertEqual(len(H.hum_notes(t, f, v, np.where(v, -20.0, -80.0))), 2)
        self.assertEqual(H.hum_notes(t, f, np.zeros(len(t), bool), np.full(len(t), -80.0)), [])


class FitWords(unittest.TestCase):
    def test_every_word_and_note_is_used_in_order(self):
        for n in (3, 8, 14, 17, 25, 40, 70):
            for m in (3, 5, 9, 14, 30):
                notes = H.read_hum(hum((TUNE * 3)[:m]))["versions"]["song"]; s, out, tunes, words = H.lay_out(syl(n), notes, .5)
                self.assertEqual(len(s), len(out), (n, m)); self.assertEqual(sorted({i for k in out for i in k["src"]}), list(range(m)))
                self.assertTrue(all(a["beat"] < b["beat"] for a, b in zip(out, out[1:]))); self.assertTrue(all(k["beats"] > 0 for k in out))
                self.assertGreaterEqual(len(s), n if n <= 5 * m else 1)

    def test_equal_counts_are_one_to_one(self):
        self.assertTrue(all(s == k == 1 for _, s, _, k in H.fit_words([False] * 13 + [True], H.read_hum(hum(TUNE))["versions"]["clean"], .5)))

    def test_pauses_in_words_and_tune_meet(self):
        h = hum(TUNE[:8]); [n.update(on=n["on"] + .8, off=n["off"] + .8) for n in h[4:]]; notes = H.read_hum(h)["versions"]["close"]        # a rest after note 4
        got = H.fit_words([i in (2, 6) for i in range(7)], notes, 60 / H.read_hum(h)["tempo_bpm"]); before = [i + s for i, s, j, k in got if j + k == 4]; self.assertEqual(before, [3])        # words pause after 3


class Service(unittest.TestCase):
    def test_words_hum_pick_none_edit(self):
        import shutil, sys
        from pathlib import Path
        from starlette.testclient import TestClient
        R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "tools")); import serve_review as S
        c = TestClient(S.app); E = R.parent / "results/studio/examples"; post = lambda f=None, **d: c.post("/api/hum", data=d, files={"file": ("a.wav", (E / f).read_bytes())} if f else None)
        o = post("speech.wav", step="words").json(); sid = o["id"]; made = [sid]
        try:
            h = post("clean_hum.wav", step="hum", id=sid); self.assertEqual(h.status_code, 200, h.text); h = h.json(); self.assertEqual((h["attempt"], len(h["versions"])), (1, 3)); self.assertNotIn("close", json.dumps(h))
            self.assertEqual(c.get(h["versions"][2]["url"]).status_code, 200); self.assertEqual(post(step="pick", id=sid, attempt="1", number="0").json()["number"], 0)
            self.assertEqual(post("silence.wav", step="hum", id=sid).status_code, 422); self.assertEqual(post("clean_hum.wav", step="hum", id=sid).json()["attempt"], 3)
            a = post(step="pick", id=sid, attempt="3", number="2").json()["score"]; b = post(step="pick", id=sid, attempt="3", number="2", edits='{"1": 2}').json()["score"]; self.assertEqual([y["midi"] - x["midi"] for x, y in zip(a["tune"], b["tune"])][:3], [0, 2, 0])
            G = dict(key_pc=0, mode="major", tempo_bpm=95, first_beat_s=.2); g = post("clean_hum.wav", step="hum", id=sid, guide=json.dumps(G)); self.assertEqual(g.status_code, 200, g.text); self.assertEqual(set(g.json()["followed"]), {"key", "beat"}); self.assertIsNone(h["followed"]); self.assertTrue(43 <= o["start_midi"] <= 67)
            for x in ("[1]", "{}", json.dumps(dict(G, key_pc=12)), json.dumps(dict(G, tempo_bpm=1e9)), json.dumps(dict(G, mode="x")), '{"key_pc":0,"mode":"major","tempo_bpm":NaN,"first_beat_s":0}'): self.assertEqual(post("clean_hum.wav", step="hum", id=sid, guide=x).status_code, 422, x)
            log = json.loads((S.LIVE_TRY_DIR / sid / "choices.json").read_text()); self.assertEqual([(q["attempt"], q["number"]) for q in log], [(1, 0), (3, 2), (3, 2)]); self.assertEqual(log[1]["version"], log[1]["shown"][1])
            for d, code in ((dict(step="x"), 400), (dict(step="pick", id="../x", attempt="1", number="1"), 404), (dict(step="pick", id=sid, attempt="9", number="1"), 400), (dict(step="pick", id=sid, attempt="3", number="7"), 400), (dict(step="pick", id=sid, attempt="3", number="1", edits='{"1": 99}'), 400), (dict(step="pick", id=sid, attempt="3", number="1", edits="[1]"), 422), (dict(step="pick", id=sid, attempt="3", number="1", edits='{"999": 1}'), 422), (dict(step="hum", id=sid), 400)):
                self.assertEqual(post(**d).status_code, code, d)
        finally:
            [shutil.rmtree(S.LIVE_TRY_DIR / i) for i in made]


if __name__ == "__main__":
    unittest.main()
