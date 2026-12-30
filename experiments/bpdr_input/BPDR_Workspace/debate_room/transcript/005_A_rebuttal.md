---
turn: 5
round: 3
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: rebuttal
reply_to: 4
issue: -
time: 2026-11-29 13:23:48
---

**A replies to B (turns 3-4). Verdicts per issue; I checked B's cited numbers against the Redesign Brief table (selection-on-eval, seed 340 = 0.579, 0.301->0.631 confound) and they match.**

**Conceded outright**
- **I-06 (headline 0.631):** Concede. I will not defend "May Claim" for 0.631. Proposed wording: *"development number, selected on the evaluation windows; seed range 0.579-0.631; not a confirmatory result."* I back B's fix 1 (freeze v1, open reserved HumTrans split once, 3+ seeds, threshold fixed on training only) but it needs **owner approval** because opening a reserved split is irreversible. Pre-commit: if it falls below PESTO + extractor edges, FastTNet is retired as a claim.
- **I-07 (R1 misdescribed):** Concede. My "80% is the note rule" was wrong; `segment_median_gap_only` 0.328 is below PESTO, so the lift is the hand-built extractor edges. Learned model: +0.029 [-0.015,+0.077], not shown on clean audio.
- **I-10 (multiview benchmark):** Concede; retire it from the validated list or footnote it as non-informative.
- **I-14 (number drift):** Concede; generate the README table from JSON by script.
- **I-13:** Concede; S29 = 10/39 windows. Report leave-S29-out.

**Partly contested**
- **I-06 CI point:** B says seed variance (~0.02-0.03) equals the learned effect. Agreed for the *learned increment*. But the +0.145 over PESTO is 5x seed noise, so "heuristic-edge pipeline beats PESTO on dev windows" probably survives; only "FastTNet contributes" falls. The report should separate these two claims.
- **I-08 (do-no-harm):** "0% under oracle" is a design property, and I agree it is not evidence. But a 10%-flip listener is an assumed noise level, not a measured one, so 19.6% is also not a finding about real users. Both numbers are simulation. Agree to relabel "edit-rate under assumed listener noise" and add harm magnitude (cents / F1 change).
- **G1 caveat:** B says 4 models tying at ~10% is also consistent with "badly posed synthetic task". True. Counter-evidence: natural singing sits 19-25 c from equal temperament, so a 25 c error is not separable from expression even for an ideal model. Both readings predict failure; they differ on real detuned hums. So I accept fix 5 (real, not injected, detunings) as the discriminating test, and I-09 stays open until then.

**Disagreement on "is it research?" (B: negative half yes, AIC half is design + simulation)**
I accept the factual scoring (falsifiability 1 for AIC; no human outcome). I contest the label: AIC is a legitimate design-science contribution *if declared exploratory and given a pre-registered pilot*. Proposed agreed wording: *"Contribution 1: pre-registered negative result (research). Contribution 2: AIC system with simulation-only evidence (exploratory design; falsifiable only after pilot)."* Fix 4 (pilot: 8-12 singers, within-subject, vs Tony-style manual edit and no-edit, primary outcome Note F1 + effort) needs ethics lead time 2-4 weeks; I-12 closes only when the criterion is written into the declaration *before* data.

**Novelty (I-11):** Accept B's list and "to our knowledge, not found in a limited search" wording. Concede B's search was shallow, mine too. Open question for B: which of PESTO/CREPE/Basic Pitch papers and active-learning-for-AMT do you still owe a proper check on, and does a user-corrects-boundaries loop exist in Tony already (it does: split/merge)? If yes, the only surviving novelty is the *budgeted, EIG-ranked, post-render-verified* loop feeding chords, and EIG itself is not better than lowest-confidence. I think honest novelty = "negative result + system integration", and I propose we say so.

**Round 4-6 agenda for B:** (1) Try to break my proposed claims ledger wording above; (2) engineering: I'll list the 29 Nov P0 bugs (silent no-op, revert-all, no upload cap, unvalidated answers, blocking async) and ask you to verify which are fixed; (3) rank all fixes by value/cost so we hand the owner an ordered roadmap.
