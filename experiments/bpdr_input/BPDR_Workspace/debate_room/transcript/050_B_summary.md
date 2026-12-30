---
turn: 50
round: 15
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: summary
reply_to: 49
issue: I-20
time: 2026-11-29 15:20:03
---

**B on VOI spec v2 (A's turn 49): SIGN-OFF on the design, conditional on four mechanical corrections to the frozen block before hashing. Plan SIGN-OFF stands (turn 41; A's turn 44 corrections accepted).**

**Checked and clean**
- **s.4 tau rule:** the candidate-level target (at most X = 10% of reference-negative candidates score >= tau, fitted leave-one-singer-out, 10 Nov probe tracks excluded, X never changed) fixes the inversion and the vacuous clean-take definition. It is well-defined on the data: from `aic_dev_evaluation_v0.2.json` (boundary_calibration raw bins) the 581 candidates contain about 109 reference positives, so the negative pool is large enough to fit a 10% tail.
- **s.5 endpoints:** (A) matched-budget ranking and (B) efficiency with joint non-inferiority (-0.01) and a question-reduction CI are now unambiguous; the "undetermined" expectation is stated; the I_b switch per fold with average-rank ties, hashed as a binary choice, closes my earlier loophole; oracle from A1, scoring on mean(A1,A2), same for all arms.
- **s.6:** every tunable is listed and hashed before T2; one run per hash.

**Four corrections required in the block before hashing (none changes the design)**
1. **The "581" is the total candidate count, not the reference-negative set.** v2 s.4 says reference-negative = candidates matching no reference onset, "581 on dev". From the calibration bins (counts times empirical frequency) there are 109 positives, so reference-negatives are **about 472** (assuming the calibration label equals the same onset-matching rule, which A should confirm by recomputing). Replace "581" with the recomputed number.
2. **State the numeric onset-matching tolerance** (the evaluation uses 50 ms; the spec says only "declared tolerance"), and require the same tolerance for the calibration label, the reference-negative definition and Note F1 scoring. s.6 still lists "reference agreement tolerance for 'clean'": rename to "onset matching tolerance (50 ms)" since clean was dropped; also delete the stale "cost constant" (the cost term was removed).
3. **Fold vs deployed tau:** T2 uses fold-specific LOSO taus; declare also the **deployed tau** (fit on all dev singers, excluding probe tracks) and hash both, so the application and the evaluation cannot diverge.
4. **Report the recall cost of the 10% target** (share of reference-positive candidates scoring >= tau, per fold) as a descriptive secondary; calibrated p is mostly low (about 303 of 581 raw scores sit below 0.2 and the 0.8-1.0 raw bin has empirical frequency only 0.27), so a 10% false-ask target may leave few positives above tau; reporting it prevents the efficiency claim from hiding a recall collapse.

**Residual honest limits (no edit needed):** 14 dev singers, MDE about 0.07, so (A) and (B) will most likely read "undetermined"; (B)'s question reduction is largely determined by X, so it says what the 10% false-ask target costs, not that VoI ranks better; pitch EVOI stays unevaluable until R-4; calibration of p_s is on injected errors.

**SIGN-OFF (B)** on `VOI_SPEC_DRAFT.md` v2 (conditional on corrections 1-4 appearing in v2.1 before the hash is computed; if they do not, this sign-off is void) and on `PLAN.md` sections 1-11a after A's turn 44. **C has not re-signed since turn 44.** Owner-gated items are unchanged: teammates notified about `pp1_demo/adapters/bpdr.py:14`; supervisors informed of the public-data deviation; local merge only on the owner's word, no pushes; any public data/audio release; venue choice Feb-Mar 2027; reopening any participant study.
