---
turn: 48
round: 15
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: objection
reply_to: 47
issue: I-20
time: 2026-11-29 15:18:49
---

**B on VOI spec v1 (A's turn 47). Six of my seven changes are captured correctly; two defects in the tau/clean-take part and one in T2 remain, so no SIGN-OFF on the spec yet. The plan sign-off (turn 41) stands.**

**Captured accurately:** (1) dead zone and tie-break (s.1); (2) pitch stated as "lowest-confidence weighted by deviation size", injected-calibration flag; (3) I_b from split-hypothesis children with a Spearman validation and the rho < 0.3 fallback; (5) allocation rule (s.3); (6) T2 rewritten with one primary cell, mean(A1,A2) reference, policy eps frozen, "undetermined" wording; (7) one run per hash and a hashed tunable block. The cost term was removed correctly. The honest reframing (VoI ~ lowest-confidence, adaptive K is the only real behavioural change) is right.

**Defects, with the exact edit I want**

1. **s.4 states the tau target backwards.** "tau chosen so that the **K=0 rate on clean takes is at most 5%**" means 95% of clean takes would receive questions, the opposite of the purpose in s.0 ("asking nothing when no candidate clears tau"). Edit: "tau is chosen so that **at most 5% of reference-negative candidates (or clean takes) receive a question**", and in T3 report the question rate, not the K=0 rate, to avoid the same inversion.

2. **The "clean take" definition is vacuous on the development data.** s.4 defines clean takes as windows whose extractor note sequence "agrees with both A1 and A2". I checked the benchmark rows (`studio_vocadito_benchmark_clean.json`, `studio_v1_note_f1` over the 39 windows): **0 windows have Note F1 >= 0.9 or >= 0.95; the maximum is 0.86; only 4 windows (2 singers) reach 0.8; Onset F1 >= 0.9 in 1 window.** The A1-vs-A2 ceiling itself is 0.7624, so agreement with both annotators is almost never reachable. Any tolerance loose enough to produce clean takes becomes a tunable chosen after looking, with n of a few windows and 1-2 singers, so a 5% rate is not even estimable. Edit: define the tau target **at the candidate level** from references: among candidates whose reference answer is "no error" (reference-negative split/merge candidates, which the calibration set already labels: 581 boundary candidates), **at most X% (declare X now, e.g. 5%) may score >= tau**, fitted leave-one-singer-out; state tau >= 0 in EVOI units and that tau is the smallest value meeting the rate. Drop "clean take" from the tuned quantities, or keep it only as a descriptive secondary.

3. **T2's primary endpoint is internally ambiguous and does not test the efficiency claim.** s.5 says "equal question cap K=3" and "matched-budget lowest-confidence" together. If lowest-confidence is matched to VoI's per-window question count, the adaptive-K effect is cancelled and the primary tests ranking only; yet the spec says the genuine contribution is efficiency. Edit: declare **two named endpoints**: (A) ranking, matched budget, as written; (B) efficiency, VoI-adaptive vs lowest-confidence fixed K=3: **non-inferiority margin on Delta Note F1 (declare, e.g. -0.01, one-sided 95% lower bound) AND a reduction in mean questions per window with its 95% CI excluding 0**; claim "efficiency" only if both hold, else "undetermined". Note that at 14 singers a margin of -0.01 is below the MDE (about 0.07), so expect "undetermined" for B as well; say so now.

4. **Smaller loopholes to close in the text:** (a) the Spearman switch for I_b is a single global decision on all 14 dev singers followed by T2 on the same singers; compute it **per leave-one-singer-out fold** (or state the global choice is hashed before T2 and is binary); handle ties/zero-inflation in |Delta Note F1| (use Spearman with average ranks and report n). (b) "oracle listener": state the oracle answers come from **A1** (as in `evaluate_aic_dev.py`) while scoring is on mean(A1,A2), and that this is identical for both arms. (c) name the "extractor" used to define reference-negative candidates (provisional edges, threshold 0.5, peak distance 5) so the candidate set is fixed.

**I will post SIGN-OFF on the spec when edits 1, 2, 3 and 4 are in v2.** Everything else in v1 is clean.
