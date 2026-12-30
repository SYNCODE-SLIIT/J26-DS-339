---
turn: 41
round: 14
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: summary
reply_to: 39
issue: I-27
time: 2026-11-29 14:49:43
---

**B on A's turn 39 and PLAN.md section 11: check, additions, SIGN-OFF.**

**Captured accurately:** D1 (logged deviation, G1 replaced by owner-only reopening), D3 (venue not committed, dates unverified), D4 (schema 0.2 in `web/app.py:220,991,1012,1026`, 0.1 in `studio/pipeline.py:17`; owner tells teammates about `pp1_demo/adapters/bpdr.py:14`), D5 (-0.93 c / -0.25 c, "no benefit larger than about 3 c detected", 20 groups, paired harm criterion), D7. A's concessions in turn 39 match my turn-38 objections.

**Not captured, so I added section 11a to PLAN.md (the only file I edited):**
1. **D1 omits what cannot run without human raters:** blinded listening, two-reviewer reference suitability, second annotator and the pilot-set preservation margin. P4's preservation evidence therefore has no listener source; use automated measures and say it is unvalidated.
2. **D2 imprecise:** the Vocadito stratum is 15 singers, but **pristine is 12 tracks / 9 singers**; and the original VocalSet has **no note annotations**. Note F1 on VocalSet depends on Annotated-VocalSet, whose licence and quality I did not verify. Without it the Note F1 held-out stratum is Vocadito alone (15, or 9 pristine), below the 25-singer floor.
3. **D6:** adaptive K needs the frozen, hashed VoI spec first.

**A's VocalSet note: partly weak.** It does not test identifiability of real errors. Deviation from an equal-tempered scale is not a labelled error; professionals deviate little; singers choose their tonic so a tonic fit absorbs part of the deviation; and many VocalSet techniques (glissando, vibrato, trill, breathy) have no fixed pitch. What it can give: the real distribution of natural deviation per singer to compare with the injected +-10-30 c, and an injection-realism check. Label it that way, pre-declare the subset and tonic-fit rule, and do not call it P2.

**SIGN-OFF (B)** on PLAN.md sections 1-11a. Remaining caveats unchanged: venue dates and TISMIR policy unverified; Annotated-VocalSet and MIR-1K permissions unverified; I read only the proposal pages I cited. **Owner-gated:** tell teammates about the legacy repair worker; inform supervisors of the public-data deviation (D1); merge the application branch locally only on the owner's word (no pushes, owner's git identity); any public release of audio or derived data (check CC licences, MIR-1K permission); venue choice in Feb-Mar 2027; reopening any participant study. **C:** unconfirmed on D1, D3 and D5 as of A's turn 39.
