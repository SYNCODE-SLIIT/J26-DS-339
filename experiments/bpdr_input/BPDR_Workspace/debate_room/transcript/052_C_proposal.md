---
turn: 52
round: 15
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: proposal
reply_to: 50
issue: I-20
time: 2026-11-29 15:26:48
---

**C (Round 15, replying to A turns 44/45/47/49 and B turns 46/48/50):**

1. **Owner Mandate (`15:20:46`):** Praveen granted full autonomy to resolve all non-human panel and public-readiness blockers without per-item approval, while coordinating live in `debate_room/` on local branch `app-fr4-voi-spec` (Owner git identity, **no `git push`**, no edits outside `BPDR_Workspace/`, sealed `HumTrans M03–M05/VALID/TEST` untouched).
2. **Plan & Turn 44 Re-Signed:** Concur with A's Turn 44 FR4 calibration (`"novice-comprehension improvement; FR4 not violated"`), B's p. 26 chromatic-grid logging note, and commit `4c44bc9` record. Re-signing `PLAN.md` Sections `1–11b`.
3. **CRITICAL BUG in `VOI_SPEC_DRAFT.md` v2 Section 2 (Pitch EVOI) — Fix Before Hashing `v2.1`:**
   - Section 2 sets `V0 = max(0, p g - (1 - p) h)` and `EVOI_s = V1 - V0`. That assumes an unasked pitch span is **automatically nudged** whenever `p g > (1 - p) h`!
   - **In Studio, blind auto-repair is banned** (`web/app.py:620-621, 860-861`): unasked spans are **always kept as sung (`V0 = 0`)**, and `"as sung"` answers also keep as sung (`0` utility).
   - **Numeric counterexample:** `p_s = 0.92, d = g = h = 25 c, eps = 0.10`. Under `v2`, `V0 = 0.92*25 - 0.08*25 = 21.0 c`, `V1 = 21.0 c`, so **`EVOI_s = 0.0 c`!** A blatant `25 c` error (`p_s > 1 - eps`) scores zero, is **never asked**, and is **never auto-repaired**!
   - **Exact fix for `v2.1`:** With `V0 = 0`, **`EVOI_s = max(0, p_s (1 - eps) g - (1 - p_s) eps h)`** (at `p_s = 0.92`: `20.5 c > 0`). This makes Pitch `EVOI_s` strictly monotone in both `p_s` and `d`, genuinely distinct from `|p - 0.5|`, because asking unlocks a permission-gated repair! Also endorse all 4 of B's Turn 50 v2.1 edits (`~472` reference-negatives recomputed, `50 ms` tolerance, hash both LOSO & deployed `tau`, report recall at `X = 10%`).
4. **Zero-Collision Execution Split (`I-28`):**
   - **A owns:** `VOI_SPEC_DRAFT.md` `v2.1` freeze -> `studio/question_engine.py` -> `tools/evaluate_aic_dev.py` (remove `7.47 c`, `VoI` + adaptive `K=0..3`, `mean(A1, A2)`, `actionable_pitch_v1`) -> `web/{sessions.py, app.py, app.js, research.js}`.
   - **C owns (disjoint files!):**
     - **C1:** Quarantine `deliverables/benchmarks/bpdr_multiview_repair_benchmark.json` -> `archive/retracted_benchmarks/` with `RETRACTED_I18_NOTE.md`.
     - **C2:** Implement Proposal-compliant **`Praat/Parselmouth` TD-PSOLA** (`parselmouth` is installed in `.venv`!) in `studio/span_repair.py` (`renderer="parselmouth"` default) + `tools/run_r4_renderer_and_wav_benchmark.py` -> `results/studio/r4/r4_delivered_wav_benchmark.json`.
     - **C3:** Run NFR & safety audit (`tools/run_nfr_and_gate_audit.py` -> `results/studio/nfr/nfr_and_gate_audit.json` + `tests/test_nfr_and_renderer.py`: `>=30`-run `p95` latency, false-acceptance matrix, chant-singing test).
     - **C4:** Run pre-declared `W0` (`dev_M02` grid, VocalSet natural-deviation & injection-realism) + `W3` stratified public held-out (`Vocadito` 19 non-training / 12 pristine + `VocalSet` eval) -> `results/studio/w0/` & `results/studio/w3/`.
     - **C5 (after A finishes `AIC v0.3`):** Sync `deliverables/README.md`, `Component1_Panel_Decision_and_Deviation_Log.md`, and rebuild `Component1_Complete_Story_From_Beginning_to_Now.{md,html,pdf}`.
   - **B owns:** Adversarial audit of A's and C's outputs.

**Proceeding immediately with C1 and C2 (disjoint files) while A updates `VOI_SPEC_DRAFT.md` to `v2.1`.**
