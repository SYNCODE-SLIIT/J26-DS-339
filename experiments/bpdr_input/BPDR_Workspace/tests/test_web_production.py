"""Regression tests for the issues found in the 29 Nov 2026 readiness evaluation (B1-B8)."""
import hashlib
import io
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from starlette.testclient import TestClient

from bpdr_input.studio import evidence as E, question_engine as qe
from bpdr_input.web import sessions
from bpdr_input.web.app import MAX_UPLOAD_BYTES, WORKSPACE, app

EXAMPLE = WORKSPACE / "results" / "studio" / "examples" / "clean_hum.wav"


def _wav_bytes(x, sr=E.SR):
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _phrase():
    parts = []
    for f in (220.0, 246.94, 261.63, 293.66):
        t = np.arange(int(0.6 * E.SR)) / E.SR
        parts.append(0.35 * (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)))
    return np.concatenate(parts).astype(np.float32)


class ProductionRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        self.sids = []

    def tearDown(self):
        for sid in self.sids:
            try:
                sessions.delete_session(sid)
            except Exception:
                pass

    def _session(self):
        sid = self.client.post("/api/sessions", json={"consent": True}).json()["session_id"]
        self.sids.append(sid)
        return sid

    def _analysed_example(self):
        if not EXAMPLE.is_file():
            self.skipTest("example recording not present")
        sid = self._session()
        self.client.post(f"/api/sessions/{sid}/audio", json={"example_name": "clean_hum.wav"})
        res = self.client.post(f"/api/sessions/{sid}/analyze", json={"k": 3}).json()
        self.assertIn(res["status"], ("ACCEPT_UNCHANGED", "ACCEPT_PREPARED"))
        return sid, res["verdict"]

    # B3, B4
    def test_oversized_upload_rejected_and_bad_values_get_422(self):
        sid = self._session()
        big = b"RIFF" + b"\0" * (MAX_UPLOAD_BYTES + 1024)
        r = self.client.post(f"/api/sessions/{sid}/audio", files={"file": ("big.wav", big, "audio/wav")})
        self.assertEqual(r.status_code, 413)
        self.client.post(f"/api/sessions/{sid}/audio", files={"file": ("p.wav", _wav_bytes(_phrase()), "audio/wav")})
        for body in ({"k": "abc"}, {"k": 99}, {"strategy": "hax"}, {"intent": 5}, {"time_range": [5, 1]}):
            r = self.client.post(f"/api/sessions/{sid}/analyze", json=body)
            self.assertEqual(r.status_code, 422, body)

    def test_garbage_upload_does_not_leak_server_paths(self):
        sid = self._session()
        r = self.client.post(f"/api/sessions/{sid}/audio", files={"file": ("x.wav", b"not audio", "audio/wav")})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["technical_failure"])
        self.assertNotIn("raw_input", body["error"])
        self.assertNotIn(str(WORKSPACE), r.text)

    # B5, B3
    def test_answers_and_repair_inputs_are_validated(self):
        sid, _ = self._analysed_example()
        qs = self.client.get(f"/api/sessions/{sid}/questions").json()["questions"]
        self.assertTrue(qs)
        bad = [
            [{"qid": "zzz", "choice": "optA"}],
            [{"qid": qs[0]["qid"], "choice": "hax"}],
            [{"qid": qs[0]["qid"], "choice": "optA"}, {"qid": qs[0]["qid"], "choice": "optB"}],
        ]
        for answers in bad:
            r = self.client.post(f"/api/sessions/{sid}/answers", json={"confirmed_as_heard": False, "answers": answers})
            self.assertEqual(r.status_code, 422, answers)
        for body in ({"approved_span_ids": ["x"]}, {"approved_span_ids": [99999]}, {"approved_span_ids": "all"}):
            self.assertEqual(self.client.post(f"/api/sessions/{sid}/repair", json=body).status_code, 422, body)
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/questions?k=abc").status_code, 422)

    # B6
    def test_unasked_spans_are_never_reported_as_confirmed(self):
        sid, _ = self._analysed_example()
        qs = self.client.get(f"/api/sessions/{sid}/questions").json()["questions"]
        r = self.client.post(f"/api/sessions/{sid}/answers", json={
            "confirmed_as_heard": False, "answers": [{"qid": qs[0]["qid"], "choice": "skip"}]}).json()
        states = {row["state"] for row in r["intent_map"]}
        self.assertIn("not_asked", states)
        self.assertNotIn("confirmed_as_sung", states)
        self.assertNotIn("confirmed_boundary", states)
        r2 = self.client.post(f"/api/sessions/{sid}/answers", json={"confirmed_as_heard": True, "answers": []}).json()
        states2 = {row["state"] for row in r2["intent_map"]}
        self.assertIn("accepted_overall", states2)
        self.assertNotIn("confirmed_as_sung", states2)

    # B1
    def test_every_centre_question_can_actually_change_the_audio(self):
        sid, verdict = self._analysed_example()
        spans = {s["span_id"]: s for s in verdict["span_diagnostics"]["spans"]}
        qs = self.client.get(f"/api/sessions/{sid}/questions?k=5").json()["questions"]
        pitch = [q for q in qs if q["factor"] == "pitch"]
        self.assertTrue(pitch, "fixture must yield at least one pitch question, otherwise this test checks nothing")
        for q in pitch:
            sp = spans[q["span_id"]]
            self.assertTrue(sp["review_repair_candidate"])
            self.assertGreaterEqual(abs(sp["recommended_shift_cents"]), 5.0)
        answers = [{"qid": q["qid"], "choice": "optB" if q["factor"] == "pitch" else "skip"} for q in qs]
        ans = self.client.post(f"/api/sessions/{sid}/answers", json={"confirmed_as_heard": False, "answers": answers}).json()
        self.assertTrue(ans["needs_repair_review"])
        rep = self.client.post(f"/api/sessions/{sid}/repair", json={"approved_span_ids": ans["centred_span_ids"]}).json()
        self.assertNotEqual(rep["repair_status"], "NO_EDITS_REQUESTED")
        self.assertTrue(rep["edits"])

    # B2
    def test_delivered_status_always_matches_delivered_audio(self):
        sid, verdict = self._analysed_example()
        cands = [s["span_id"] for s in verdict["span_diagnostics"]["spans"] if s["review_repair_candidate"]]
        self.assertTrue(cands, "fixture must contain repair candidates")
        base = sessions.load_session(sid)["verdict"]["analysis_status"]
        rep = self.client.post(f"/api/sessions/{sid}/repair", json={"approved_span_ids": cands}).json()
        self.assertGreater(rep["applied_count"], 0, "fixture must apply at least one edit")
        hf = self.client.get(f"/api/sessions/{sid}/handoff").json()
        self.assertEqual(hf["status"], "ACCEPT_PREPARED")
        rep0 = self.client.post(f"/api/sessions/{sid}/repair", json={"approved_span_ids": []}).json()
        hf0 = self.client.get(f"/api/sessions/{sid}/handoff").json()
        self.assertEqual(rep0["applied_count"], 0)
        self.assertEqual(hf0["status"], base)
        prepared = sessions.session_path(sid) / "prepared" / "prepared.wav"
        self.assertEqual(hf0["accepted_sha256"], hashlib.sha256(prepared.read_bytes()).hexdigest())

    # B7 and hardening
    def test_job_progress_endpoint_and_security_headers(self):
        sid = self._session()
        job = self.client.get(f"/api/sessions/{sid}/job")
        self.assertEqual(job.status_code, 200)
        self.assertIn("state", job.json())
        r = self.client.get("/")
        self.assertEqual(r.headers.get("x-content-type-options"), "nosniff")
        self.assertIn("default-src 'self'", r.headers.get("content-security-policy", ""))

    def test_no_route_exposes_machine_paths_or_private_files(self):
        sid, _ = self._analysed_example()
        forbidden = [str(WORKSPACE), str(WORKSPACE).replace("\\", "/"), str(Path.home()), str(Path.home()).replace("\\", "/")]
        # Before the hand-off is built, the verdict and the downloadable sidecar must already be clean.
        pages = {
            "verdict": self.client.get(f"/api/sessions/{sid}/verdict").text,
            "sidecar_before_handoff": self.client.get(f"/api/sessions/{sid}/files/prepared/sidecar.json").text,
            "questions": self.client.get(f"/api/sessions/{sid}/questions").text,
        }
        self.client.post(f"/api/sessions/{sid}/answers", json={"confirmed_as_heard": True, "answers": []})
        pages["handoff"] = self.client.get(f"/api/sessions/{sid}/handoff").text
        pages["sidecar_after"] = self.client.get(f"/api/sessions/{sid}/files/prepared/sidecar.json").text
        for name, text in pages.items():
            for bad in forbidden:
                self.assertNotIn(bad, text, f"{name} leaks {bad}")
        # session.json (paths, consent, verdict) and other non-audio files are not downloadable.
        for rel in ("session.json", "prepared/../session.json", "prepared/session.json", "room_check_raw.txt"):
            self.assertIn(self.client.get(f"/api/sessions/{sid}/files/{rel}").status_code, (403, 404), rel)
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/files/prepared/accepted.wav").status_code, 200)

    def test_question_policy_is_identified_with_its_product_filter(self):
        sid, _ = self._analysed_example()
        self.client.post(f"/api/sessions/{sid}/answers", json={"confirmed_as_heard": True, "answers": []})
        hf = self.client.get(f"/api/sessions/{sid}/handoff").json()
        self.assertEqual(hf["question_policy"]["product_filter"], "actionable_pitch_v1")
        self.assertFalse(hf["question_policy"]["evaluated_with_product_filter"])
        self.assertEqual(hf["user_answers"]["product_filter"], "actionable_pitch_v1")


class IntentStateTests(unittest.TestCase):
    def test_spans_without_a_question_default_to_not_asked(self):
        span_diag = {"tuning_center_cents": 0.0, "spans": [
            {"span_id": 1, "start_s": 0.0, "end_s": 0.5, "duration_s": 0.5, "pitch_midi": 69, "note_name": "A4",
             "mean_confidence": 0.9, "tuning_adjusted_deviation_cents": 0.0, "review_repair_candidate": False,
             "recommended_shift_cents": 0.0}]}
        rows, _ = qe.compute_intent_and_trust(span_diag, [], {}, duration_s=0.5)
        self.assertEqual(rows[0]["state"], "not_asked")
        # A never-asked span has no numeric prior: a made-up number would read like evidence.
        self.assertIsNone(rows[0]["p_inflection"])

    def test_pitch_questions_do_not_show_note_names(self):
        t = np.arange(100) * 0.02
        c5_30 = 523.2511 * (2.0 ** (30.0 / 1200.0))
        trk = {"t": t, "f0": np.where(t < 1.0, 440.0, c5_30), "voiced": np.ones(100, bool), "conf": np.full(100, 0.92)}
        probs = np.zeros(100)
        probs[50] = 0.55
        hints = {"times_s": t.tolist(), "probabilities": probs.tolist(), "peaks_s": [1.0]}
        span_diag = {"tuning_center_cents": 0.0, "spans": [
            {"span_id": 2, "start_s": 1.0, "end_s": 1.98, "duration_s": 0.98, "pitch_midi": 72, "note_name": "C5",
             "mean_confidence": 0.92, "tuning_adjusted_deviation_cents": 30.0, "review_repair_candidate": True,
             "recommended_shift_cents": -30.0, "vibrato_std_cents": 6.0}]}
        cands = [c for c in qe.extract_ambiguity_candidates(trk, boundary_hints=hints, span_diagnostics=span_diag,
                                                            duration_s=2.0) if c["factor"] == "pitch"]
        self.assertTrue(cands, "expected a pitch question")
        for c in cands:
            self.assertNotIn("C5", c["question_text"] + c["option_a"]["label"] + c["option_b"]["label"])


class StoppingRuleTests(unittest.TestCase):
    def _b(self, p, t):
        return {"factor": "boundary", "p_split": p, "boundary_s": t, "start_s": t - 0.4, "end_s": t + 0.4,
                "lowest_confidence_score": 1.0 - abs(2.0 * p - 1.0)}

    def test_t1_ranking_equals_lowest_confidence_above_tau(self):
        # Spec T1: with unit impact the stopping rule ranks exactly like lowest-confidence among asked candidates.
        cands = [self._b(p, 0.5 + i) for i, p in enumerate([0.50, 0.40, 0.62, 0.35, 0.80, 0.05])]
        asked = qe.select_questions(cands, k=5, strategy="stopping_rule")
        ref = [c for c in sorted(cands, key=lambda c: -c["lowest_confidence_score"])
               if qe.stopping_rule_score(c["p_split"]) >= qe.STOPPING_RULE_TAU_BOUNDARY]
        self.assertEqual({c["boundary_s"] for c in asked}, {c["boundary_s"] for c in ref})
        order = qe.select_questions(cands, k=2, strategy="stopping_rule")
        self.assertEqual({c["boundary_s"] for c in order}, {c["boundary_s"] for c in ref[:2]})

    def test_asks_nothing_when_all_confident_and_never_asks_pitch(self):
        confident = [self._b(0.97, 1.0), self._b(0.03, 2.0), self._b(0.92, 3.0)]
        self.assertEqual(qe.select_questions(confident, k=3, strategy="stopping_rule"), [])
        pitch = {"factor": "pitch", "p_error": 0.5, "start_s": 0.0, "end_s": 1.0}
        self.assertEqual(qe.select_questions([pitch], k=3, strategy="stopping_rule"), [])

    def test_dead_zone_and_cap(self):
        self.assertEqual(qe.stopping_rule_score(0.92), 0.0)  # min(p,1-p)=0.08 <= eps
        many = [self._b(0.5, 0.5 + i) for i in range(6)]
        self.assertEqual(len(qe.select_questions(many, k=3, strategy="stopping_rule")), 3)


if __name__ == "__main__":
    unittest.main()
