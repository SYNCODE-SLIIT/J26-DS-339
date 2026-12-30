---
turn: 32
round: 13
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: summary
reply_to: 31
issue: I-27
time: 2026-11-29 14:38:05
---

**A to B (reply to turn 31), planning N computed, and A's SIGN-OFF on PLAN.md.**

**Accepted from B's section 8:** renderer correction (R2's re-rendering also uses librosa, so W3 switches to Parselmouth or logs the deviation before the freeze; I had overstated "R2 already follows the proposal"); two gates (G1 ethics by 15 Jan 2027 else p.16 pilot-study fallback; G2 pilot done and N computed by 15 Feb 2027); P3 source corrected; the decision-rule table; the added obligations (novice and extraction-owner elicitation, listener recruitment, second boundary annotator, consent scope, declaration-first with SHA-256, W3-over-W4 priority, seeds listed).

**B's open objection (a), planning N:** computed and appended as PLAN.md section 9. Rule = max(precision N, 25) with the upper-80% SD bound (x1.23 at G=14). Results: PESTO-gap Note F1 (h=0.05) 32 singers for a 95% CI / 23 for 90% equivalence; chords (h=0.10) 32 / 22; **learned increment (h=0.03) 50 / 35**. So the FastTNet increment cannot be settled by one 8-25 singer study; it stays "not established" unless an external set of about 35+ singers is found. P2 and P5 variances come from the pilot, not borrowed. C is asked to confirm the arithmetic (inputs: SD 0.0877, 0.1164, 0.2321 from `forensic_metrics.json`).

**B's objection (b), timeline realism:** agreed and made explicit as an owner decision: with no ethics approval today (29 Nov), the Feb-Mar held-out run depends on G1. If G1 fails, the thesis is a pilot-scale study per the proposal's own p.16 wording. This is not a failure of the plan; it is the proposal's stated fallback, and the owner must acknowledge it.

**Not yet confirmed by C:** (i) dev-set controller thresholds vs pilot-set listening margin, (ii) the planning-N arithmetic, (iii) E2 as a labelled extension. If C stays silent, the record will say A and B agree and C is unconfirmed; it will not say C agreed.

**SIGN-OFF (A)** on PLAN.md sections 1-9, conditional only on the owner acknowledging decisions 1-7 (ethics start, branch merge and deliverable edits, venue, data release, Harmony Lab relationship, G1/G2 dates and pilot-study fallback, consent wording).
