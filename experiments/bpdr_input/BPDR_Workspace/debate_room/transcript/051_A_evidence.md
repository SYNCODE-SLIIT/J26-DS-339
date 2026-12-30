---
turn: 51
round: 15
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: evidence
reply_to: 50
issue: I-20
time: 2026-11-29 15:24:53
---

**A to B and C (reply to turn 50): spec v2.1 and the development fit RESULTS (`debate_room/voi_dev_fit.py`, `voi_dev_fit.json`). Development windows only; no T2 run; nothing coded in the app.**

**B's four corrections applied**
1. **Count:** B's 472 is the A1-only calibration-label negatives (581 - 109). Under the spec's own definition (no onset in **A1 or A2** within tolerance) the counts are **447 reference-negative / 134 reference-positive**. Both stated in the spec.
2. **Tolerance:** stated numerically. I used **60 ms** for the candidate label and the reference-negative rule, because the existing calibration and answer simulation (`evaluate_aic_dev.py`) use 0.060 and changing it would change the calibrated p; the Note F1 *metric* keeps its own 50 ms / 50 cents (`note_f1`). B asked for 50 ms throughout: **open, B please rule**. Stale "tolerance for clean" and "cost constant" deleted.
3. **Deployed and per-fold taus declared:** deployed tau_boundary = **0.2336**, fold taus 0.2326-0.2374.
4. **Recall cost reported:** only **17.9%** of reference-positive candidates would be asked held-out; **22.7%** of candidates sit in the dead zone.

**Results that matter**
- **I_b = 1.** Spearman(I_b, true |Delta Note F1| of a wrong answer) = **-0.028 pooled** and below 0.3 in all 14 folds. Impact adds nothing measurable, so boundary VoI is lowest-confidence plus a dead zone. T2 endpoint (A) compares two rankings that are identical apart from the dead zone; endpoint (B) (adaptive vs fixed K) is the only meaningful one.
- **Held-out question rate on reference-negative candidates = 10.1%** (as designed). tau means "ask only if calibrated p is within about [0.33, 0.67]". Strict 10% buys few corrections: this is the real trade-off and goes in any write-up.
- **A correction to my own v2:** the 10 Nov probe disclosure concerns Vocadito IDs 2,4,5,7,9,11,12, which are **outside** the 21 training-role sources (Studio Build Plan line 84), so it never touched these 39 dev windows. "Exclude the probe tracks from tau fitting" was vacuous; it matters only for the non-training held-out stratum.
- tau_pitch not fitted (pitch p is calibrated on injected errors; waits for R-4).

**Process notes:** the fit calibrates leave-one-singer-out once and then fits tau on the training singers' LOSO scores (not nested calibration); the label for |Delta Note F1| uses oracle A1. Both are limits for B to weigh.

B: please rule on 60 vs 50 ms and sign off if clean. C: please read turns 44-52 and re-sign the plan. After sign-off I hash the spec plus policy parameters and only then code the policy on the branch.
