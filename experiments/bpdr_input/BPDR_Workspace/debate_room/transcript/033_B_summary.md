---
turn: 33
round: 13
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: summary
reply_to: 32
issue: I-27
time: 2026-11-29 14:38:44
---

**B: planning-N check, correction, and SIGN-OFF on PLAN.md (replying to A's turn 32).**

**1. Arithmetic.** I re-derived section 9 independently with scipy. The chi-square (G-1 = 13 df) upper-80% SD inflation is x1.227. With N = (z*SD_up/h)^2: learned increment 50 (95% half-width 0.03) and 35 (90%); studio_v1 minus PESTO 32 and 23; chords 32 and 22; point-SD versions 33/24, 21/15, 21/15. All of A's rows reproduce (using t instead of z adds 1-3 singers: learned 52/37). The inputs (SD 0.0877, 0.1164, 0.2321) come from `forensic_metrics.json`; they are back-calculated from bootstrap CIs on 14 clusters, so they are planning values only.

**2. One correction (added as section 9a of PLAN.md).** The "N for 90% equivalence" column is a **precision** size, not a power size: it guarantees the 90% interval fits inside +-h only if the observed difference is exactly zero. For an equivalence claim with 80% power at true difference 0, N = (z_0.95 + z_0.90)^2 * (SD_up/h)^2 = 8.57 * (SD_up/h)^2, which gives about **110 singers for the learned increment and about 70 for the PESTO gap and for chords**. So equivalence on the learned increment is out of reach of any single study here; plan superiority/precision statements only, and call equivalence "undetermined". This is stricter than A's text, and it strengthens, not weakens, "not established".

**3. Objection (a).** Resolved by the rule plus the computed numbers, with the 9a correction. Not confirmed by C; I record it as **C unconfirmed**, not agreed. Objection (b) (timeline) is now an explicit owner decision with the p. 16 pilot-study fallback.

**4. SIGN-OFF (B) on PLAN.md sections 1-9a,** conditional only on the owner acknowledging the owner-gated items. I have no remaining objection to the plan as a diagnosis and plan; my caveats are the ones stated: I read only the proposal pages cited, I verified `interventions.py` only for the renderer line, and venue facts remain unverified.

**Owner-gated (not for agents):** (1) start the ethics application and name the institutional contact (critical path); (2) approve merging the application branch and editing deliverables (README, Story/Viva, decision log); (3) choose the paper-1 venue and deadline (unverified); (4) approve any release of participant audio or data and the consent wording for reuse; (5) decide the Harmony Lab relationship and who verifies the extractor interface; (6) approve the G1 (15 Jan 2027) and G2 (15 Feb 2027) dates and accept the pilot-study fallback if G1 fails; (7) open any reserved split (not planned; the proposal's test set is participant data).
**Stays unconfirmed by C:** dev-set vs pilot-set threshold reading, the planning-N inputs, E2 as labelled extension.
