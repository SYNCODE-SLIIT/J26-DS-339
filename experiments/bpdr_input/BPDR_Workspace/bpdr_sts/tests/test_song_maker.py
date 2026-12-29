import unittest
from types import SimpleNamespace

import numpy as np

from bpdr_sts import song_maker as M


def speech(n=8, sr=16000, f=120.0):
    """n vowel-like buzzes with short gaps: a stand-in for spoken syllables."""
    x = np.zeros(int((n * .25 + .3) * sr)); spans = []
    for i in range(n):
        a = .1 + i * .25; t = np.arange(int(.18 * sr)) / sr; y = sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 12)) * np.hanning(len(t)) ** .3 * .1; x[int(a * sr):int(a * sr) + len(t)] += y
        spans.append(SimpleNamespace(onset_s=a, offset_s=a + .18, vowel_core_start_s=a + .03, vowel_core_end_s=a + .15))
    t = np.arange(0, len(x) / sr, .01); v = np.array([any(s.onset_s <= u <= s.offset_s for s in spans) for u in t]); return x.astype(np.float32), sr, t, np.where(v, f, np.nan), v, spans


class SongMakerTests(unittest.TestCase):
    def test_new_tunes_fit_the_words_and_end_at_home(self):
        for style in M.NEW:
            for seed in range(8):
                for sizes in ([3], [5, 7], [4, 10, 3, 8], [10] * 4):
                    t = M.new_tune(sizes, style, seed); n = t["notes"]; self.assertEqual(len(n), sum(sizes)); self.assertEqual(n[-1]["semi"] % 12, 0)
                    self.assertTrue(all(k["beats"] >= .5 for k in n)); self.assertTrue(all(k["semi"] % 12 in M.NEW[style]["scale"] for k in n)); self.assertLessEqual(max(abs(b["semi"] - a["semi"]) for a, b in zip(n, n[1:])), 9)
                    self.assertAlmostEqual(n[-1]["beat"] + n[-1]["beats"], t["beats"]); self.assertAlmostEqual(sum(c[1] for c in t["chords"]), t["beats"])

    def test_another_seed_gives_another_tune(self):
        self.assertGreater(len({tuple(k["semi"] for k in M.new_tune([7, 7], "new_bright", s)["notes"]) for s in range(6)}), 3)

    def test_known_tunes_have_whole_bars_and_matching_chords(self):
        for k, v in M.KNOWN.items():
            self.assertEqual(sum(d for _, d in v["notes"]) % 4, 0, k); self.assertEqual(sum(d for _, d in v["notes"]), 2 * len(v["chords"]), k); self.assertEqual(M.known_tune(9, k)["beats"] % 4, 0)

    def test_voice_follows_the_score(self):
        import pyworld as pw
        x, sr, t, f, v, spans = speech(); r = M.make_song(x, sr, t, f, v, spans, 120.0, "twinkle"); y = r["voice"].astype(np.float64); f0, u = pw.harvest(y, sr)
        for k in r["score"]["notes"]:
            q = (u > k["onset_s"] + .1) & (u < k["onset_s"] + .7 * k["duration_s"]) & (f0 > 0); self.assertLess(abs(69 + 12 * np.log2(np.median(f0[q]) / 440) - k["midi"]), .5)
        self.assertTrue(np.isfinite(r["song"]).all()); self.assertLessEqual(np.abs(r["song"]).max(), .94); self.assertEqual([k["midi"] - r["score"]["notes"][0]["midi"] for k in r["score"]["notes"]][:7], [0, 0, 7, 7, 9, 9, 7])

    def test_too_few_words_and_unknown_tune(self):
        x, sr, t, f, v, spans = speech(2); self.assertIsNone(M.make_song(x, sr, t, f, v, spans, 120.0))
        with self.assertRaises(ValueError):
            M.make_song(x, sr, t, f, v, spans, 120.0, "x")

    def test_near_silence_is_not_sung(self):
        x, sr, t, f, v, spans = speech(10); x = x.copy(); x[int(1.8 * sr):] *= .01      # the last three are room noise
        self.assertEqual(M.make_song(x, sr, t, f, v, spans, 120.0)["score"]["syllables_found"], 7)

    def test_short_soft_sound_alone_is_not_sung(self):
        x, sr, t, f, v, spans = speech(8); x = x.copy(); k = spans[-1]; x[int(1.8 * sr):] *= .15; self.assertEqual(len(M.drop_quiet(spans, x, sr)), 8)      # soft but next to words: kept
        k.onset_s += .02; k.offset_s = k.onset_s + .08; del spans[5:7]; self.assertEqual(len(M.drop_quiet(spans, x, sr)), 5)

    def test_long_speech_is_cut_to_a_short_song(self):
        x, sr, t, f, v, spans = speech(140); r = M.make_song(x, sr, t, f, v, spans, 120.0, "ode"); self.assertLessEqual(len(r["song"]) / sr, M.MAX_SONG_S + 2); self.assertLess(r["score"]["syllables_sung"], r["score"]["syllables_found"])


class SongServiceTests(unittest.TestCase):
    def test_endpoint(self):
        import shutil, sys
        from pathlib import Path
        from starlette.testclient import TestClient
        R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "tools")); import serve_review as S
        c = TestClient(S.app); wav = (R.parent / "results/studio/examples/speech.wav").read_bytes(); r = c.post("/api/song", files={"file": ("a.wav", wav)}, data={"style": "twinkle"}); self.assertEqual(r.status_code, 200, r.text); o = r.json()
        try:
            self.assertEqual(c.get(o["song_url"]).status_code, 200); q = c.post("/api/song", data={"id": o["id"], "style": "new_sad", "seed": "2"}).json(); self.assertEqual((q["id"], q["score"]["mode"]), (o["id"], "minor"))
        finally:
            shutil.rmtree(S.LIVE_TRY_DIR / o["id"])
        for d, code in (({"style": "zz"}, 400), ({"style": "ode", "id": "../../x"}, 404), ({"style": "ode", "seed": "-1"}, 400), ({"style": "ode"}, 400)):
            self.assertEqual(c.post("/api/song", data=d).status_code, code)


if __name__ == "__main__":
    unittest.main()
