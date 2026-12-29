"""Tests for the BPDR-STS v2.1 Interactive Vocal Studio & metrics."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
from starlette.testclient import TestClient

BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))
sys.path.insert(0, str(BPDR_STS_ROOT / "tools"))
from bpdr_sts.metrics import (  # noqa: E402
    compute_melodic_interval_std,
    compute_mfcc_cosine_similarity,
    paired_significance_test,
)
from serve_review import app, render_vocal_with_chords  # noqa: E402


class TestReviewApp(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_metrics_mfcc_interval_and_paired_wilcoxon(self):
        sr = 16000
        t = np.arange(sr) / sr
        sig_a = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        sig_b = (0.3 * np.sin(2.0 * np.pi * 1800.0 * t) + 0.15 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
        self.assertGreater(compute_mfcc_cosine_similarity(sig_a, sig_a, sr), 0.99)
        self.assertLess(compute_mfcc_cosine_similarity(sig_a, sig_b, sr), 0.85)

        self.assertEqual(compute_melodic_interval_std([60.0, 60.0, 60.0, 60.0]), 0.0)
        self.assertGreater(compute_melodic_interval_std([60.0, 62.0, 67.0, 64.0, 60.0]), 1.5)

        stat = paired_significance_test([0.8, 0.85, 0.78, 0.82, 0.79, 0.84], [0.2, 0.25, 0.18, 0.22, 0.19, 0.24])
        self.assertEqual(stat["n"], 6)
        self.assertAlmostEqual(stat["mean_diff"], 0.6, places=4)
        self.assertLess(stat["p_value"], 0.05)

    def test_index_and_overview(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("BPDR-STS v3", r_idx.text)
        self.assertIn("decodeAudioData", r_idx.text)
        self.assertIn("btn-rec-start", r_idx.text)

        r_ov = self.client.get("/api/overview")
        self.assertEqual(r_ov.status_code, 200)
        data = r_ov.json()
        self.assertIn("audio_groups", data)
        self.assertIn("genres", data)
        self.assertIn("figures", data)
        self.assertIn("phase5_v3", data)
        self.assertEqual(set(data["genres"].keys()), {"pop", "jazz", "lofi", "gospel"})

    def test_dashboard_data_is_complete_and_current(self):
        import build_dashboard
        d = self.client.get("/api/dashboard").json()
        self.assertEqual(d, json.loads(json.dumps(build_dashboard.data)), "run tools/build_dashboard.py")
        for q in d["questions"]:
            for c in q["charts"]:
                self.assertIn(c, d["charts"])
        for c in d["charts"].values():
            self.assertTrue((BPDR_STS_ROOT.parent / c["source"]).is_file(), c["source"])
            names = {s["name"] for s in c["series"]}
            for p in (p for r in c["rows"] for p in r["points"]):
                self.assertIn(p["s"], names)
                if p["lo"] is not None:
                    self.assertTrue(p["lo"] <= p["v"] <= p["hi"])
        page = (BPDR_STS_ROOT / "Component1_Research_Dashboard.html").read_text(encoding="utf-8")
        self.assertNotIn("const EMBEDDED = null;", page)

    def test_audio_and_figures_traversal_guard(self):
        r_bad = self.client.get("/api/audio/phase4/../../secret.wav")
        self.assertIn(r_bad.status_code, (400, 404))

        r_bad_fig = self.client.get("/api/figures/../../secret.png")
        self.assertIn(r_bad_fig.status_code, (400, 404))

        r_wav = self.client.get("/api/audio/examples/speech.wav")
        self.assertEqual(r_wav.status_code, 200)
        self.assertGreater(len(r_wav.content), 1000)

    def test_render_vocal_with_chords(self):
        sr = 16000
        chunks = []
        for freq in (261.63, 293.66, 329.63, 392.00):
            t = np.arange(int(sr * 0.45)) / sr
            chunks.append((0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32))
        melody = np.concatenate(chunks)
        with tempfile.TemporaryDirectory() as tmp:
            in_wav = Path(tmp) / "vocal.wav"
            out_wav = Path(tmp) / "combined.wav"
            sf.write(in_wav, melody, sr, subtype="PCM_24")
            info = render_vocal_with_chords(in_wav, out_wav, bpm=100.0, genre="pop")
            self.assertIsNotNone(info)
            self.assertTrue(out_wav.is_file())
            self.assertGreater(out_wav.stat().st_size, 1000)

    def test_chords_follow_the_repair_key(self):
        sr = 16000
        t = np.arange(int(sr * 0.5)) / sr
        melody = np.concatenate([0.3 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in (59, 62, 64.4, 66, 62, 59)])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hum.wav"
            sf.write(p, melody.astype(np.float32), sr, subtype="PCM_24")
            body = self.client.post("/api/try", files={"file": ("hum.wav", p.read_bytes(), "audio/wav")},
                                    data={"intent": "singing", "key": "11:minor"}).json()
        self.assertEqual((body["note_repair"]["key_pc"], body["note_repair"]["key_mode"]), (11, "minor"))
        self.assertEqual(body["combined_chords"]["inferred_tonic_pc"], 2)

    def test_live_try_endpoint_with_genre(self):
        sr = 16000
        t = np.arange(sr) / sr
        sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tone.wav"
            sf.write(p, sig, sr, subtype="PCM_24")
            with p.open("rb") as f:
                r = self.client.post(
                    "/api/try",
                    files={"file": ("tone.wav", f, "audio/wav")},
                    data={"genre": "lofi"},
                )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["genre"], "lofi")
        self.assertIn(body["status"], ("ACCEPT_UNCHANGED", "ACCEPT_DRIFT_CORRECTED", "ACCEPT_MUSICALIZED"))
        self.assertIsNotNone(body["accepted_url"])
        self.assertIn("harmonizability_score_before", body)
        self.assertIn("harmonizability_score_after", body)


if __name__ == "__main__":
    unittest.main()
