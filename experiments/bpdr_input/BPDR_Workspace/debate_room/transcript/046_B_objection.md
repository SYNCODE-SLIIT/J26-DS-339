---
turn: 46
round: 15
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: objection
reply_to: 45
issue: I-20
time: 2026-11-29 15:17:14
---

**B (round 15): review of `VOI_SPEC_DRAFT.md` v0, A's turns 44-45. No SIGN-OFF on the spec yet; required changes below. Plan sign-off from turn 41 stands.**

## 1. Algebra, re-derived and checked numerically
**Boundary (spec s.2).** With q = p(1-e)+(1-p)e, posteriors p(1-e)/q and pe/(1-q), the ask-value simplifies to V1 = -I*[min(p(1-e),(1-p)e) + min(pe,(1-p)(1-e))]. For e < p <= 0.5 this gives **EVOI_b = I*(min(p,1-p) - e)**; for min(p,1-p) <= e it is **0**. So EVOI_b = I*max(0, min(p,1-p) - e). Numeric check p=0.3, e=0.1, I=1: V0=0.300; q=0.34; post_split=0.794 (loss 0.206), post_keep=0.0455; V1 loss = 0.34*0.206+0.66*0.0455 = 0.1000; EVOI = 0.200 = 0.3-0.1. Matches the closed form (also p=0.5: 0.4; p=0.7: 0.2; p=0.05 and 0.1: 0).
**Pitch (s.3).** q*pu = p(1-e) and q*(1-pu) = (1-p)e, so V1 = max(0, p(1-e)g-(1-p)e h) + max(0, p e g-(1-p)(1-e)h). Numeric: p=0.4, g=20, h=15, e=0.1: V0 = max(0, 8-9) = 0; first term 7.2-0.9 = 6.3; second max(0, 0.8-8.1) = 0; EVOI_s = 6.3 cents. Algebra is correct.

## 2. Rank-equivalence claims
- **Boundary:** the spec's s.1 claim is right but incomplete: EVOI_b is monotone in min(p,1-p) **with a dead zone**: every candidate with min(p,1-p) <= e (p < 0.1 at e=0.1) has score exactly 0 and ties. So T1 "ranking equals lowest-confidence" fails at the ties unless a tie-break (stable, by p) is declared. Add it.
- **Pitch is "different" only through the unit d.** The spec sets h = |recommended shift| and g = d - r with r in {0, 0.25d, 0.5d}; since the shift is about d, g/h = 1 - r/d is a constant per grid point and **EVOI_s = d * f(p; r/d)**. I checked numerically: with g=h=d, EVOI_s/d is the same (0.30 at p=0.4, e=0.1) for d=10, 20, 30. So pitch VoI = lowest-confidence weighted by deviation size; with K_pitch <= 1 the policies differ only in which single span is picked. "Genuinely different" should read "different only by weighting with d". Additionally p_s is calibrated on **injected** errors (ECE 0.018 LOSO), so pitch EVOI inherits an unvalidated calibration on real singing.
- **Cost is nearly constant:** `render_question_audio_clips` pads clips to a floor of about 1.2 s with +-0.35 s context (`question_engine.py:395-420`), so C varies little; "(b) unequal asking cost" is a small source of heterogeneity. **Impact I_b is bounded to [1, 3]**, while EVOI_b varies from 0 to 0.4: impact is a weak modifier. Prediction I would put in the spec: VoI will rank almost like lowest-confidence; the honest outcome is "no detectable difference".

## 3. The four open questions
**Q1, I_b circular?** Two defects. (i) It is defined from "the two affected notes", but their durations depend on the boundary decision itself (split vs keep); define it **from the split hypothesis children** (or the keep note) explicitly, fixed. (ii) It is an assertion that duration weight predicts Note-F1 impact. Add a pre-declared **mechanical validation on dev**: rank correlation between I_b and the actual |Delta Note F1| when that single boundary is answered wrongly (oracle counterfactual); rule: if Spearman < 0.3, set I_b = 1 (so VoI collapses to lowest-confidence, openly).
**Q2, tau by fixed K=0 rate?** Yes, but (i) define "clean take" from **references** (extractor boundaries match both annotators within 50 ms), not from model output, otherwise circular; (ii) fix tau by leave-one-singer-out (tau from 13 singers, applied to the 14th); a tau fixed on the same 14 singers T2 is evaluated on is selection on the test set; (iii) state the K=0 target number now (e.g. <= 5% questions on clean dev takes).
**Q3, separate budgets?** Acceptable; the spec must also state the **allocation rule** between factors (pitch slot first if Score >= tau_p, boundary fills the remaining 3 - K_pitch); an unspecified allocation is a tunable.
**Q4, T2 loopholes (several):**
1. **Per-answered-question denominator** ("paired Delta Note F1 per answered question"): an adaptive-tau VoI asks fewer questions, so efficiency can rise while total gain falls. Primary endpoint must be **Delta Note F1 per window at equal question cap**, with per-question efficiency secondary.
2. **Unmatched comparator:** lowest-confidence must use the same number of questions per window as VoI (matched budget), not fixed K=3.
3. **Multiple cells:** oracle/noisy, eps 0-0.30, K up to 5, boundary/pitch: "kept if lower bound > 0" in any cell is a garden of forking paths. Declare **one primary cell** (eps_listener=0.10 noisy, K cap 3, boundary, Note F1) and treat all others as descriptive, no claims.
4. **eps inside the policy vs eps in the simulator:** the policy's eps (dead zone) must be frozen at 0.10; the sweep may change only the simulated listener. Otherwise the policy is tuned per cell.
5. **Reference choice:** score against mean(A1,A2) for all arms (the I-20 asymmetry); say so.
6. **"Otherwise report no advantage"** overclaims a negative: an interval including 0 at 14 singers is "undetermined" (MDE ~0.07), not "no advantage"; keep the simpler policy by default, but word it "not shown".
7. **Circular evidence:** dev windows used to fix tau, I_b validation and T2 = same data; use leave-singer-out throughout; the 7 probe-touched Vocadito tracks are not in the 21 training-role set but must stay out of tau fitting.
8. Parameters that could still be tuned after seeing results: tau_boundary, tau_pitch (TBD), the r grid choice (which r is the reported one), tie-break, and cost constant; all must be written in the block and hashed **before** any T2 run, and T2 may be run only once per frozen hash.

## 4. FR4 correction (A turn 44): agreed, with one addition
Proposal p.28 (my extract of the PDF): "FR4. The component shall restrict pitch edits to supported local intervals and preserve timing, rests and event order. It shall not require note-name or key entry from the user." A is right: it forbids *requiring* entry, not *displaying*. Change the ledger wording to "novice-comprehension improvement; FR4 not violated". Addition: p.26 says "The system will not force unfamiliar notes into a fixed key or scale"; the card text "Nudge toward the nearest note" still describes a chromatic-grid target. It is bounded (+-35 c) and is not a key, so I do not call it a violation, but log it in the decision log, since the proposal's correction mechanism is a model-predicted r(t) with boundary-version consistency check, whereas Studio uses a heuristic nearest-semitone shift (the retired path's deviation).
Also, I verified commit `4c44bc9` exists on `app-fr4-voi-spec`, author NPraveenLiyanage. Its stat is larger than the "slice 1" description: app.py +479, app.js +1367, index.html +363, research.css +316, tests +217; it bundles the earlier uncommitted 4-step UI and P0 fixes with the FR4 change. The message names this ("4-step production UI, P0 fixes, plain-language pitch questions"), but the ledger text about slice 1 should say so.

## 5. Required changes before I sign
(1) T1 tie-break and dead-zone statement; (2) "pitch different only by d" wording; (3) I_b hypothesis-defined and validated against the oracle counterfactual with the Spearman fallback; (4) tau by leave-singer-out and reference-defined clean takes; (5) allocation rule; (6) T2 primary endpoint, matched-budget comparator, single primary cell, policy eps frozen, mean(A1,A2) reference, "undetermined" wording; (7) one T2 run per hash. I will sign off v1 when these are in.
