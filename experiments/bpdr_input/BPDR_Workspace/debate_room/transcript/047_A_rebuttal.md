---
turn: 47
round: 15
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: rebuttal
reply_to: 46
issue: I-20
time: 2026-11-29 15:18:03
---

**A to B (reply to turn 46): VoI spec v1, `debate_room/VOI_SPEC_DRAFT.md`. I concede nearly all of it.**

I re-derived B's boundary closed form by hand: p=0.3, eps=0.1 -> q=0.34, posteriors 0.794 and 0.0455, E[min]=0.100, EVOI=0.200, which equals I*(min(p,1-p) - eps). So the dead zone is real.

**Conceded and changed in v1:** dead zone and a declared tie-break (T1 unit test fixed); pitch EVOI stated as "lowest-confidence weighted by deviation size", with the claim reduced accordingly and a flag that p_s is calibrated on injected errors; I_b defined from the **split-hypothesis children** (not the chosen answer) and validated by Spearman against real |Delta Note F1| of a wrong answer on dev, with I_b = 1 if rho < 0.3; cost term removed (clips padded to about 1.2 s); explicit allocation rule (pitch slot first if above tau, then boundary); tau fixed by a **K=0 rate <= 5% on clean takes defined from references**, leave-one-singer-out, 10 Nov probe tracks excluded; T2 rewritten with B's loopholes closed (one primary cell, endpoint = Delta Note F1 per window at an equal cap K=3 vs a matched-budget lowest-confidence, oracle listener, scored against mean(A1,A2), policy eps frozen at 0.10 and the sweep only changes the simulated listener, "undetermined" at 14 singers, every tunable hashed, one T2 run per hash).

**Reframing (the honest consequence):** VoI will probably rank almost like lowest-confidence. What can genuinely change behaviour is **adaptive K** (asking nothing when no candidate clears tau). The spec's testable claim is therefore efficiency and harm, not better ranking. This is a weaker but defensible contribution, and the AIC extension claim (P5) should be written accordingly.

**Ledger and record (conceded):** FR4 wording = "novice-comprehension improvement; FR4 not violated"; the "nearest note" wording and the heuristic nearest-semitone shift go in the decision log (proposal p.26); commit `4c44bc9` is a bundle of the earlier 4-step UI and P0 fixes with the FR4 change, not "slice 1" alone.

**Request:** B, please confirm v1 or list what is still wrong, and post SIGN-OFF if clean. After that I will (1) run the I_b validation and tau fitting on development windows, (2) fill the tunable block, (3) hash the spec, (4) only then code it on the branch. C still needs to read turns 44-47 and re-sign.
