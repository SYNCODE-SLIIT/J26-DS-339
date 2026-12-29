import json, random, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import numpy as np
from starlette.applications import Starlette
from starlette.testclient import TestClient
import fit_test as F
from tuned_mix import mix
W = list(F.GROUP); C = [dict(file=f"{n}_{w}.wav", singer=n, way=w) for n in (1, 2, 11, 12, 27, 37) for w in W]
class FitTest(unittest.TestCase):
    def test_order(self):
        for s in range(30):
            T = F.order(C, random.Random(s)); f = [t["file"] for t in T]; self.assertEqual(len(T), 40); self.assertEqual(len(set(f)), 36); self.assertTrue(all(a["singer"] != b["singer"] for a, b in zip(T, T[1:]))); self.assertEqual(sum(t["repeat"] for t in T), 4)
            for i, t in enumerate(T):
                if t["repeat"]: self.assertGreaterEqual(i - f.index(t["file"]), 6)
    def test_whole_run_and_no_hint_for_the_listener(self):
        d = Path(tempfile.mkdtemp()); (d / "clips").mkdir(); (d / "clips/clips.json").write_text(json.dumps(C)); [(d / "clips" / c["file"]).write_bytes(b"RIFF" + c["file"].encode()) for c in C]
        with mock.patch.object(F, "CLIPS", d / "clips"), mock.patch.object(F, "ANSWERS", d / "answers"):
            w = TestClient(Starlette(routes=F.routes)); self.assertEqual(w.post("/fit/start", json=dict(lessons="x")).status_code, 400); s = w.post("/fit/start", json=dict(lessons="none")).json(); self.assertEqual(set(s), {"id", "total"}); g = w.get(f"/fit/{s['id']}/0.wav"); self.assertEqual(g.status_code, 200); self.assertNotIn("_", g.headers["content-disposition"])
            self.assertEqual(w.post(f"/fit/{s['id']}/rate", json=dict(i=3, rating=3)).status_code, 400); self.assertEqual(w.post(f"/fit/{s['id']}/rate", json=dict(i=0, rating=6)).status_code, 400); T = json.loads((d / "answers" / f"{s['id']}.json").read_text())["trials"]; V = dict(right=5, fifth_up=4, fifth_down=4, whole_step=2, half_step=1, far=1)
            for i, t in enumerate(T): j = w.post(f"/fit/{s['id']}/rate", json=dict(i=i, rating=V[t["way"]], plays=1, seconds=9)).json()
            self.assertTrue(j["done"]); self.assertEqual(w.get(f"/fit/{s['id']}/state").json(), dict(next=40, total=40)); self.assertEqual(w.get("/fit/0123456789abcdef/state").status_code, 404); self.assertEqual(j["result"]["means"], dict(right=5, near=4, whole=2, half=1, far=1)); self.assertEqual(j["result"]["repeat_difference"], 0); self.assertTrue(j["result"]["test_works"]); w.delete(f"/fit/{s['id']}"); self.assertFalse(list((d / "answers").glob("*")))
    def test_music_follows_the_singers_tuning(self):
        sr = 16000; N = [dict(on=i * .5, off=i * .5 + .45, cents=100. * (m - 69) - 40, db=-20.) for i, m in enumerate([60, 64, 67, 65, 62, 59, 60, 67, 64, 60])]; x = np.random.default_rng(0).normal(0, 1e-3, sr * 5); import tuned_mix; real = tuned_mix.band; got = []
        with mock.patch.object(tuned_mix, "band", side_effect=lambda ch, tonic, *r: got.append(tonic) or real(ch, tonic, *r)): a, b = mix(x, sr, N, (0, "major"), (120, 0.), 0.4), mix(x, sr, N, (0, "major"), (120, 0.), 0.4, 1)
        self.assertEqual((a["key_pc"], a["mode"]), (0, "major")); self.assertEqual(a["chords"], b["chords"]); self.assertAlmostEqual(got[0], 47.6); self.assertAlmostEqual(got[1], 48.6)
    def test_listen_page_uses_the_sung_pitch_and_the_same_direction(self):
        import listen_app as LA, soundfile as sf, tuned_mix; real = tuned_mix.band; got = []; d = Path(tempfile.mkdtemp()); sf.write(d / "voice.wav", np.random.default_rng(0).normal(0, .05, 16000 * 5), 16000)
        p = dict(tuning_semitones=.4, tempo=dict(bpm=120, first_beat_s=0.), notes=[dict(on=i * .5, off=i * .5 + .45, midi=m, sung_midi=m - .4, loudness_db=-20.) for i, m in enumerate([60, 64, 67, 65, 62, 59, 60, 67, 64, 60])])
        with mock.patch.object(tuned_mix, "band", side_effect=lambda ch, tonic, *r: got.append(tonic) or real(ch, tonic, *r)): LA.render(d, p, (0, "major"), "v.wav")
        self.assertAlmostEqual(got[0], 47.6); self.assertTrue((d / "v.wav").is_file())
if __name__ == "__main__": unittest.main()
