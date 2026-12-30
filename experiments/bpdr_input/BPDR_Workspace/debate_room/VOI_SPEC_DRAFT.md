# Calibrated-confidence stopping rule with VoI scoring - SPEC v2.3 (Agent A; supersedes v2.2 after B's turn 58 and C's turn 52)

Status: **frozen as v2.3** (see `FROZEN_voi_v2_3.json`; v2.2's T2 run is VOID, see section 8). Earlier text: ready to hash (B's condition, turn 53: apply E1-E6, re-run at 50 ms with nested calibration, record SHA-256 of script, JSON and spec in the frozen block). Hashes are in `FROZEN_voi_v2_2.json`, not in this file (a file cannot contain its own hash). T2 runs once per hash. Any change to a rule, parameter or file changes the hash and voids the freeze.

## 0. What this spec honestly is
VoI scoring cannot rank questions differently from lowest-confidence here: boundary EVOI = I_b * max(0, min(p,1-p) - eps) is monotone in confidence, and the dev fit shows I_b has no measurable relation to the damage of a wrong answer (section 5b), so I_b = 1. The policy is therefore a **calibrated-confidence stopping rule**: ask only when the calibrated probability is uncertain enough (score >= tau), otherwise ask nothing. Pitch EVOI is lowest-confidence weighted by deviation size and is unevaluable until R-4. The only testable claim is **efficiency and harm** (fewer questions at non-inferior quality), reported as a trade-off against the recall cost.

## 1. Boundary question, candidate b
- Candidates: `extract_ambiguity_candidates` with the `studio_v1` boundary hints and model probabilities (not the provisional edges alone); boundary factor only. p_b = calibrated P(true split) from the existing leave-one-singer-out calibration recipe (`evaluate_aic_dev.py`). eps = policy listener-flip rate, frozen at 0.10.
- EVOI_b = I_b * max(0, min(p_b, 1 - p_b) - eps). **Ask rule: score >= tau_boundary** (>=, matching the code). Dead zone: min(p,1-p) <= eps scores 0. Tie-break: lower |p - 0.5|, then earlier time.
- I_b (from split-hypothesis children) is defined in `voi_dev_fit.py`; **frozen choice: I_b = 1** (pooled Spearman -0.028, below 0.3 in all 14 folds).

## 2. Pitch question (corrected in v2.3, C turn 52)
- Auto-repair is banned in the app: an unasked pitch span is **kept as sung**, so the no-ask value is **V0 = 0**, not max(0, p g - (1-p) h). With g = d - r (gain if nudged and unintended), h = |recommended shift| (harm if nudged and intended, capped at 35 c), p_s = calibrated P(unintended), eps = 0.10: **EVOI_s = V1 = max(0, p(1-eps) g - (1-p) eps h) + max(0, p eps g - (1-p)(1-eps) h)**. (v2.2's V0 > 0 made a blatant 25 c error with p = 0.92 score 0 and never be asked.)
- r grid {0, 0.25 d, 0.5 d}; the contaminated 7.47 c is banned; p_s is calibrated on injected errors. **tau_pitch not fitted; the stopping_rule strategy asks no pitch questions; no pitch claim before R-4.**

## 3. Budgets
Total K <= 3, K_pitch <= 1. Pitch slot first if EVOI_s >= tau_pitch, then boundary candidates by descending EVOI_b with EVOI_b >= tau_boundary. K = 0 is valid. Cost treated as constant.

## 4. tau
- **ONE onset tolerance: 50 ms** for the candidate label, the reference-negative rule, the oracle answers and the scoring (B turn 53; the 60 ms variant is reported as descriptive sensitivity only, section 5b).
- **Label, negative set and oracle all use A1 only** (E2). A2 is used only in the scoring reference mean(A1, A2) for T2 (declared, E5): the |Delta Note F1| validation of I_b uses A1.
- tau_boundary = smallest value such that at most X = 10% of reference-negative candidates score >= tau (X never changed). **Nested calibration (E1):** for each held-out singer, tau uses only the other singers, with calibration recomputed by an inner leave-one-singer-out. Deployed tau uses all 14 singers' leave-one-singer-out scores.
- The 10 Nov probe (Vocadito IDs 2,4,5,7,9,11,12) is outside the 21 training-role sources and does not touch these 39 dev windows. The 21 files were looked at many times, so dev numbers are selection-contaminated (Studio Build Plan line 199).

## 5. Pre-declared tests
- **T1 (unit test):** with I_b = 1 and constant g, h, the boundary ranking equals lowest-confidence ranking; asserts the identity. This replaces endpoint (A), which compared identical rankings (E6).
- **T2, single endpoint, one run per hash:** efficiency = VoI-adaptive K (stopping rule) vs fixed K = 3 lowest-confidence. Claim "efficiency" only if **both** hold: Delta Note F1 non-inferior (lower 95% bound > -0.01) **and** the 95% CI on the reduction in mean questions per window excludes 0. Oracle answers from A1, scoring vs mean(A1, A2), identical for both arms, singer-cluster paired bootstrap. Expected verdict: **"undetermined"** (margin below the 14-singer MDE of about 0.07); never worded "no effect".
- Secondary, descriptive: eps sweep 0-0.30 of the simulated listener (policy eps stays 0.10); edit rate and cents change on untouched originals; question rate; recall cost.
- T4 (pitch value in cents): only after R-4.

## 5b. Dev-fit results at 50 ms, nested calibration, A1-only (`voi_dev_fit.json`; dev windows only; no T2 run)
39 windows, 581 candidates, **92 reference-positive / 489 reference-negative**; pooled Spearman(I_b, |Delta Note F1|) = -0.028 (I_b = 1 in all 14 folds); **deployed tau_boundary = 0.2133**; held-out **question rate on reference-negative candidates = 8.6%**; held-out **recall on reference-positive = 19.6%**; **30.1%** of candidates in the dead zone. Calibrated p within about [0.31, 0.69] is asked. Sensitivity (B's earlier non-nested 50 ms run, 60 ms run by A): the conclusions do not depend on tolerance or nesting.

## 6. Frozen block
Listed with values in `FROZEN_voi_v2_2.json`: eps_policy, X, tolerance, ask rule, tie-break, I_b choice, K caps, allocation rule, endpoints and margin, tau_deployed, per-fold taus, SHA-256 of this spec, of `voi_dev_fit.py` and of `voi_dev_fit.json`, and the existing `question_engine.policy_hash(params)` for reference.

## 7. Record notes (not spec)
- FR4: "nudge toward the nearest note" is bounded to +-35 c and still implies a chromatic-grid target (proposal p.26); logged in the decision log, not a violation; Studio uses a heuristic nearest-semitone shift.
- Commit `4c44bc9` bundles the earlier uncommitted 4-step UI and P0 fixes with the FR4 change (11 files); it is not "slice 1" alone.

## 8. T2 history and v2.3 changes
- The v2.2 T2 run (commit a63d25d) is **void as a frozen test and exploratory**: it used 60 ms, an in-sample deployed tau, and T2 code and `stopping_rule` outside the hash, and had no run log (B turn 58, I-29).
- v2.3 adds to the hash: `tools/evaluate_aic_dev.py` and `studio/question_engine.py`; sets 50 ms for labels, answers and scoring; passes the **per-fold frozen tau** of the held-out singer to the selector; and makes the evaluator **refuse to run if any frozen file differs or if T2 was already run for this freeze** (`T2_RUN_LOG.json`).
