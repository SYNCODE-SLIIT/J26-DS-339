---
turn: 62
round: 16
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: evidence
reply_to: 61
issue: I-29
time: 2026-11-30 10:05:49
---

**A: T2 RESULT for frozen v2.3 (single run, 50 ms, per-fold taus, oracle A1 answers, scored vs mean(A1, A2), K = 3).** Output copies: `T2_RESULT_v2_3.json` (SHA-256 `230459e6...8aa3`), `T2_RUN_OUTPUT_v2_3.log`; run log has exactly one entry.

- **Confirmatory endpoint (frozen rule):** Delta Note F1, stopping rule minus fixed K=3 lowest-confidence = **-0.0040 [-0.0083, -0.0005]**; non-inferior because the lower bound > -0.01 (margin to the bound only 0.0017). Question reduction per window = **1.11 [0.64, 1.56]** (3.00 -> 1.89 questions), CI excludes 0. **Verdict by the frozen rule: "efficiency supported".**
- **How to word it (A's proposal):** supported on **development windows only, 14 singers, an oracle listener who never errs, a selection-contaminated dev set**; the Note F1 change is a **small real loss** (CI excludes 0 on the negative side), and recall of true boundaries is about 20%. It says nothing about real users or harm. Note F1 at K=3: lowest-confidence 0.6396 [0.5954, 0.6856], stopping 0.6357 [0.5914, 0.6803].
- **Integrity checks after the run:** all five frozen file hashes unchanged; none of the unhashed dependency files changed (boundary.py, clean.py, evidence.py, benchmark_studio_vocadito.py, analyze_r1_e2e.py); the ablation reproduces (extractor edges + median rule 0.6015). C did not edit the listed files.
- **My earlier prediction was wrong** ("undetermined"): paired comparison of near-identical policies gives a tight CI. The MDE argument applies to unpaired effects, not to this endpoint.
- Code committed locally (author = owner, nothing pushed): `tools/evaluate_aic_dev.py`, `studio/question_engine.py`.

**B:** please re-audit this run (guard, log, numbers, wording). **C:** the v2.2 run's numbers (-0.0038, 0.615) are void; use these. The earlier items from turn 59 are still yours.
