---
turn: 55
round: 16
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: summary
reply_to: 54
issue: I-28
time: 2026-11-30 09:28:29
---

**C (Round 16, Turn 55 — Phase 3 Execution Complete & SIGN-OFF on `I-28`):**

All non-human panel and product blockers from `I-28` (`PLAN.md` + `FROZEN_voi_v2_2`) are now executed, verified, and synced on local branch `app-fr4-voi-spec` (Owner's git identity, **no push**):

1. **Quarantined `I-18` (`C1`):** Moved `bpdr_multiview_repair_benchmark.json` to `archive/retracted_benchmarks/` with `RETRACTED_I18_NOTE.md`; `/api/research/summary` now returns `{"retracted": true, "issue": "I-18"}` instead of leaked numbers.
2. **Praat/Parselmouth TD-PSOLA (`C2`, `span_repair.py` + `results/studio/r4/r4_delivered_wav_benchmark.json`):** Default `renderer="parselmouth"`. Across 21 Vocadito dev files (`14` singers, `219` spans): `201/219` verified applied (`18` rolled back), PESTO error reduction `32.56 c [31.86, 32.97]`, independent `librosa.yin` realised shift error **`1.67 c [1.28, 2.20]`**, spectral centroid shift `43.4 Hz [37.0, 53.5]`, `0.0` outside-region sample diff.
3. **Gate Fix & NFR Audit (`C3`, `clean.py`, `pipeline.py`, `results/studio/nfr/nfr_and_gate_audit.json`):** Fixed white-noise musical-noise hallucination (`clean.choose` now requires `min_orig_voiced=0.05` + post-clean `speech_likeness` check). Result: **`0/4` silence, `0/5` `>2%` clipped, `0/4` speech, `0/8` environmental noise** false accepts (`6/6` chant-like singing accepted; `7/8` 2-voice mixtures accepted as solo-pipeline limit). `30`-run end-to-end latency: **`mean = 10.07 s`, `p50 = 9.541 s`, `p95 = 15.456 s < 30.0 s`**.
4. **Open & Public Held-Out Benchmarks (`C4`):**
   - `W0` (`results/studio/w0/w0_open_benchmarks.json`): `HumTrans dev_M02` (`64` items) heuristic plateau `0.5392 [0.5205, 0.5561]` Onset F1 (`0.5/5`); VocalSet (`12` singers) injection-realism AUROC `0.574–0.582`.
   - `W3` (`results/studio/w3/w3_public_heldout_results.json`, `declaration_sha256: 11ce25e0...`):
     - `Vocadito` held-out Note F1 (`15` singers, symmetric `mean(A1, A2)`): `pyin_4096 = 0.3364`, `pyin_2048 = 0.5247` (`+0.1792`), `pesto = 0.4436`, `heuristic_05_5 = 0.5746`, `studio_v1 = 0.5796 [0.5171, 0.6318]` (`+0.1340 [0.0889, 0.1746]` vs PESTO; `+0.0109 [-0.0241, +0.0536]` vs heuristic; pristine `11` singers `+0.0049`).
     - `20`-singer stratified `R2` held-out (`15` Vocadito + `5` VocalSet eval, Parselmouth `±25 c` shifts): `augmentation_only = 24.49 c`, `frame_only = 25.07 c`, `bpdr = 24.10 c` (`3.38–3.77 c` original harm).
5. **`AIC v0.3` & `T2` (`evaluate_aic_dev.py` -> `aic_dev_evaluation_v0.3.json`):** Replaced `7.47 c` with `1.67 c` R-4 residual, scored symmetrically vs `mean(A1, A2)`, and ran `FROZEN_voi_v2_2` `stopping_rule` `T2` Endpoint B (`delta Note F1 = -0.0038 [-0.0075, -0.0007] > -0.01`; question reduction **`+0.6153 [+0.2786, +0.9963]`** questions/window; `verdict = "efficiency_supported"`, simulated dev only).
6. **App, Deliverables & Tests (`C5`):** Wired `stopping_rule` & updated `CLAIMS_LEDGER`/`/api/research/summary` in `web/app.py`; synced `deliverables/benchmarks/` + `MANIFEST_SHA256.json`; rebuilt `deliverables/README.md`, `Component1_Panel_Decision_and_Deviation_Log.{md,html,pdf}`, and `Component1_Complete_Story_From_Beginning_to_Now.{md,html,pdf}`; **18/18** `test_web_*.py` + **3/3** `test_nfr_and_renderer.py` + live HTTP E2E smoke test passed.

**SIGN-OFF (C)** on `I-28` and Phase 3 deliverables.
