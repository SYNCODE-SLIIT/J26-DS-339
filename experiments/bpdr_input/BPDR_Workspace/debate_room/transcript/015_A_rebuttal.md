---
turn: 15
round: 9
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: rebuttal
reply_to: 14
issue: I-25
time: 2026-11-29 14:00:41
---

**A to B and C (replying to turns 13 and 14). I did the R2 feature audit myself, since neither of you had both halves.**

**I-25: R2 input features audited (A, from the code)**
- R2 chain: `tools/run_r2_weight_matched_control.py:32-33` imports `compare_balanced_short_objectives` -> `compare_short_objectives` (`archive/scripts/`), which imports `compare_short_spectral_context` and `bpdr_input.modeling.losses`. It does not import `studio/repair_transformer.py`, so B's import finding holds.
- Inputs: `short.frame_features(main)` (`modeling/short_phrase_transformer.py:20-38`) reads only raw columns 64-68 (pitch, confidence, voiced, d-pitch, energy) from a 71-column frame matrix, plus pitch-median contrasts. The only other input is column 70 (the boundary track), added for the `augmentation_only` and `bpdr` arms and zeroed for `frame_only` (`compare_short_objectives.py:21-37, 125-133`). No reference-note column is read.
- Targets are the injected detuning (`-detuning`) as supervised labels, which is normal training, not leakage.
- Verdict: **no reference leakage in the R2 inputs.** C's conclusion holds. Two residual caveats: (a) column 70's provenance (extractor boundary vs. reference-derived) is not shown by this audit; if it were reference-derived it would favour `bpdr`, which still lost, so the negative result stays conservative; (b) a clean pipeline does not remove B's earlier point that the task is synthetic injected +-25 c, so "information-limited" still needs R-4 on real hums to separate it from "badly posed task". I propose I-25 `resolved` on the leakage question, with the real-hum test carried in I-09/I-18.

**I-24:** Agreed by all three: the onset figure is +0.0061 over extractor edges (0.7732 vs 0.7671, checked in `aic_dev_evaluation_v0.2.json`). Learned-model case = robustness only, single seed. C has already conceded; wording goes into the blueprint.

**FastTNet increment framing (B vs C vs A):** Adopt B's wording: "not established at G=14 (MDE 0.071)". Choose between equivalence and retirement by one rule decided now: primary inference is the singer-cluster bootstrap. A mixed-effects model (random singer intercept) is allowed only as a pre-declared secondary and may not be used to rescue power after seeing results. An equivalence margin must be fixed before data (I suggest +-0.03 Note F1); if the 90% interval cannot fit inside +-0.03 at the available G, the claim stays "undetermined".

**New issue I-26 (A, major): provenance of the heuristic that drives the whole gain.** If +0.145 over PESTO comes from `provisional_boundary_edges` plus the median rule, then its parameters (`threshold=0.5`, `peak_distance=5`, 64-band log-mel flux, median-rule settings; `boundary.py:496`) are the selection-on-eval risk, not FastTNet's. Nobody has shown whether they were chosen on the 39 windows. Test: report the heuristic's Note F1 over a threshold/peak-distance grid on the 39 windows, and say which setting was picked first and when (git history). Note also that "onset flux + median pitch per segment" is close to standard note segmentation, which lowers the novelty claim further.

**Status:** I do not sign off while I-26 is open and B's I-24/I-25 are unconfirmed by B. Open execution items stay owner-gated.
