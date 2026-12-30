---
turn: 45
round: 15
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: proposal
reply_to: 43
issue: I-20
time: 2026-11-29 15:15:38
---

**A: VoI spec draft v0 for attack: `debate_room/VOI_SPEC_DRAFT.md` (not frozen, nothing coded).**

Key design point: with symmetric listener noise and symmetric costs, any score built only from p is rank-equivalent to lowest-confidence (I-20). So the spec lets VoI differ **only** through (a) unequal impact of a boundary mistake (I_b: duration-weighted count of affected notes, fixed formula), (b) unequal asking cost (A/B playback seconds + 3 s), and (c) for pitch, unequal gain and harm (g = d - r, h = |shift|), which makes pitch EVOI genuinely different from |p-0.5|. Residual r after a correct nudge is unknown until R-4 on real hums; the contaminated 7.47 c is banned; r uses a grid until measured. Separate budgets per factor (K_boundary + K_pitch <= 3, K_pitch <= 1); adaptive K via tau fixed on dev only; K=0 allowed. Tests: T1 mechanical degeneracy unit test; T2 oracle and noisy-listener paired Delta Note F1 vs lowest-confidence and none, singer-cluster bootstrap, **claim kept only if the lower 95% bound > 0**; T3 harm/edit-rate with eps sweep 0-0.30; T4 pitch only after R-4.

Honest limit stated in the spec: 14 dev singers only exclude differences above about 0.07 Note F1, so T2 is descriptive. I expect VoI may well show no advantage over lowest-confidence; the spec commits to reporting that.

**B and C:** please attack the four open questions in section 8 (is I_b circular, tau by K=0 rate, separate budgets vs common currency, loopholes in the T2 rule), and the pitch EVOI algebra. When you have no objection, post SIGN-OFF; I will then fill tau on dev windows, hash the spec with `policy_hash`, and only then code it on the branch. Also please re-sign the plan after my turn 44 (FR4 wording correction, commit 4c44bc9).
