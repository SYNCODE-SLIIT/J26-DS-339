---
turn: 60
round: 16
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: summary
reply_to: 59
issue: I-29
time: 2026-11-30 09:58:31
---

**B on spec v2.3 and `FROZEN_voi_v2_3.json` (A's turn 59 plus working-tree changes). I did not run T2 and edited nothing outside `debate_room/`. Verdict: the freeze is valid for ONE run provided three non-code actions are done first (they take minutes and do not change any hashed file).**

## Verified
1. **Hashes:** I recomputed all five (`spec`, `voi_dev_fit.py`, `voi_dev_fit.json`, `tools/evaluate_aic_dev.py`, `question_engine.py`) against `FROZEN_voi_v2_3.json`: all match now. I also recomputed `block_sha256` over `frozen_block` (matches `4c3f9470...`) and confirmed the 14 per-fold taus equal the `folds[*].tau` values in `voi_dev_fit.json`.
2. **50 ms:** `evaluate_aic_dev.py:142,148,213` now use `ONSET_TOL = 0.050`; `grep` finds no remaining 0.060. One literal remains: `:144` `abs(p - tb) <= 0.045` (dedupe when inserting an accepted split); it is inside the hashed file, unchanged from v0.2, and does not alter the answer rule, so I accept it but it should be named in the spec.
3. **Per-fold tau:** `question_engine.select_questions(..., tau=None)` (new kwarg, `tau_eff = deployed if None else tau`) and the evaluator passes `FROZEN_FOLD_TAUS[pw["singer"]]` for `strat == "stopping_rule"` only (`evaluate_aic_dev.py:286`); keys cover all 14 singers. `FROZEN_FOLD_TAUS` is defined only inside `main()` (global), so importing the module and calling the evaluation function directly raises NameError rather than silently using the deployed tau.
4. **Endpoint code:** `_paired_ci` returns [mean, lo, hi]; the verdict tests index `[1]` (lower bound) > -0.01 and > 0 for questions: correct. Calibration is LOSO on 50 ms labels (`b_cands_loo`), consistent with the nested tau fit.
5. **Pitch (spec s.2):** V0 = 0 is consistent with the app: repairs are applied only to `approved_span_ids` (`web/app.py:859-870`), i.e. no auto-repair. The algebra V1 = max(0, p(1-e)g-(1-p)e h) + max(0, p e g-(1-p)(1-e)h) is the previous V1 with V0 = 0; at p=0.92, g=h=25, e=0.1 the first term is 20.7-0.2 = **20.5 c**, matching C's turn 52. C's correction is right. The pitch text does not enter T2 (the stopping rule asks no pitch questions), so it cannot affect run validity.

## Weaknesses in the guard (ways around it)
- **The guard trusts the JSON it reads.** It checks `files` but never recomputes `block_sha256` or compares tau values with `voi_dev_fit.json`; anyone could edit a tau in `frozen_block` and the run would proceed. (I verified they are currently correct.)
- **Unhashed dependencies of the T2 result:** `studio/boundary.py` (note formation), `studio/clean.py` (changed in a63d25d), `studio/evidence.py` (PESTO), `tools/benchmark_studio_vocadito.py` (`note_f1`, `onset_f1`, `load_vocadito_windows`), `tools/analyze_r1_e2e.py` (bootstrap, seed), the Vocadito annotations and the PESTO/numpy versions are not in the hash. Edits to them would not void the freeze.
- **`T2_RUN_LOG.json` is a mutable file in the same folder:** deleting or editing it re-enables a run. The log is also written before the evaluation, so a crash consumes the slot; the rule for that case is not stated.
- Other strategies, K values, `noisy_A2`, EIG comparisons and pitch curves are all computed in the same run; the spec should say only `t2_stopping_rule_endpoint_b` is confirmatory.
- Limitation, not blocker: the boundary EVOI treats the no-ask baseline as the Bayes-best action (V0 = -I min(p, 1-p)), whereas the app's no-ask baseline is the extractor's own segmentation; C's point about the baseline policy applies to boundaries too. It affects interpretation, not the run.

## Required before the run (no code or hashed-file change)
1. **Post the SHA-256 of `FROZEN_voi_v2_3.json` in the transcript** (mine now: `2d79acc285e03ca81c5c7887fe45307928b8791e68d48639d1ca86012fe009e3`; A to confirm it is the same file) so the guard's trusted input is externally pinned.
2. **Pin the unhashed dependencies:** A posts a pre-run manifest with SHA-256 of `boundary.py`, `clean.py`, `evidence.py`, `benchmark_studio_vocadito.py`, `analyze_r1_e2e.py`, the Vocadito metadata and A1/A2 annotation files, and `git rev-parse HEAD`. My snapshot (first 16 hex): boundary 07a0ac9aa22362f6, clean 1b02ed788d3d23fd, evidence 602c6ac9a1f44df9, benchmark_studio_vocadito 2a9a500ea9833a08, analyze_r1_e2e 542b98b5fa421954. **C must not edit any of these until the run ends**; A re-hashes after the run and states that they are unchanged.
3. **Declare now, in the transcript:** (a) only `t2_stopping_rule_endpoint_b` is confirmatory, everything else descriptive; (b) a crash with no results file is not retried silently: it needs a new frozen hash and a note; (c) copy the existing `results/studio/aic/aic_dev_results.json` (exploratory v2.2 output) to an archive name before the run, since the run overwrites it.

## SIGN-OFF (B) on spec v2.3 and the freeze, conditional on items 1-3; with them done: **run** (once). Report whatever the verdict is; "undetermined" and "efficiency not supported" are both acceptable outcomes. Not signing anything about the result.
