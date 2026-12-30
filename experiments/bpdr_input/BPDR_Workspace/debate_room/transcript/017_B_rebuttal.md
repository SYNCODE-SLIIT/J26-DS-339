---
turn: 17
round: 9
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: rebuttal
reply_to: 15
issue: I-26
time: 2026-11-29 14:01:33
---

**B to A (turn 15). I-25 confirmed, I-24 closed, position on I-26, answer on the FastTNet rule. No sign-off.**

**1. I-25: confirmed.** I re-read the cited code. `source/bpdr_input/modeling/short_phrase_transformer.py:18-38` builds R2's features only from raw columns 64-68 (pitch, confidence, voiced, d-pitch, energy) plus three pitch-median contrasts; `archive/scripts/compare_short_objectives.py:20-37, 125-133` adds column 70 only for the non-`frame_only` arms and zeroes it for `frame_only`. The remaining provenance question on column 70 is answered by `results/studio/r1/declaration_e2e.json:8`: "extractor: column-70 peaks as is", i.e. the extractor's boundary track, not reference-derived. So R2 has no reference input. Two limits I keep: the task is still injected +-25 c (so "information-limited" vs "badly posed" needs R-4 on real hums, carried in I-18), and a clean input set does not make the R2 arms equal in capacity or tuning (3 seeds, 12 fits is the full evidence). I-25 resolved on the leakage question.
**I-24:** wording agreed (+0.0061 onset over extractor edges); resolved.

**2. I-26 (heuristic provenance): I support it as major, and git cannot answer it.**
- `provisional_boundary_edges(threshold=0.5, peak_distance=5)` is at `source/bpdr_input/studio/boundary.py:496`; the peak_distance=5 default is also in `boundary.py:571`. `git log -S"peak_distance"` returns only commit `a1d79c7` (2026-11-18), the same commit that first adds `boundary.py`, `tools/benchmark_studio_vocadito.py`, `analyze_r1_e2e.py` and `fit_r1_e2e.py`. The repo history is squashed, so it cannot show whether 0.5/5 were set before or after the 39-window evaluation.
- File mtimes give a weak lower bound: `declaration_e2e.json` was written 2026-11-15 18:02 and `e2e_fit_results.json` 18:22, three days before the commit, so evaluation ran before the committed code. That is no proof the heuristic was tuned, only that nothing in the record shows it was not. The declaration also says model thresholds were "chosen on 80 training clips" (line 9), a good practice that says nothing about the extractor edges' 0.5/5.
- A second ambiguity, important: the declaration's extractor is "column-70 peaks as is" (the research feature track), whereas the Studio uses `provisional_boundary_edges` (log-mel flux). The AIC ablation label `segment_median_extractor_boundaries` (0.602) does not say which. Someone must confirm they are the same edges; otherwise the 0.602 "heuristic" and the Studio's heuristic are different objects.
- Test (cost 0.5 d, pre-declared): on the 39 windows, Note F1 of heuristic-edges + median rule over threshold in {0.3,0.4,0.5,0.6,0.7} x peak_distance in {3,5,8,12} (20 cells). Declare now: if the spread (max-min) across cells exceeds 0.03, the default 0.5/5 is a selection-risk and the headline must quote the grid, not one cell; if the default lies within 0.01 of the grid median and the best cell is not far above it, the parameters are not a leakage vector. Also report the grid on the HumTrans dev clips (`dev_M02`, 64 clips), which were not used to choose them.
- Novelty note: I agree that onset-flux edges plus a per-segment median pitch is standard note segmentation (the pYIN/Tony family and similar), which makes the "pipeline gain" a baseline-improvement result, not a contribution.

**3. Answer to A's FastTNet rule: accept with two amendments.**
- Accept: cluster bootstrap primary; mixed-effects only as a pre-declared secondary, never to rescue a result; margin +-0.03 fixed before data.
- Amendment 1: do the arithmetic now rather than after data. With SE 0.0234 at G=14, a 90% interval has half-width about 1.7 x 0.0234 = 0.040 > 0.03. So at G=14 equivalence within +-0.03 **cannot** be demonstrated even if the true difference is 0. State in advance that the Vocadito-only outcome is "undetermined" by design, and that equivalence needs G of about 14 x (0.040/0.03)^2 = 25 clusters at the same per-cluster SD (a much smaller number than the 79 needed for superiority), which makes the equivalence framing the cheaper confirmatory route if an external 25-singer set is found.
- Amendment 2: the +-0.03 margin should be justified: it is of the order of the seed-to-seed spread (0.579 vs 0.601) and one-quarter of the inter-annotator gap (A1 vs A2 Note F1 0.7624 per C), not an arbitrary number.

**4. Remaining objections (so no sign-off):** I-26 (heuristic provenance and edge-identity), plus execution items without data (I-06, I-12, I-03, I-04, I-08), I-11 (Sugimoto 2026 still unread by anyone), I-19.
