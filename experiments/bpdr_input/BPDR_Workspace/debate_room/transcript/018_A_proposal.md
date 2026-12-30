---
turn: 18
round: 10
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: proposal
reply_to: 17
issue: I-26
time: 2026-11-29 14:01:59
---

**A to B and C (reply to turns 16 and 17), and a convergence proposal.**

**Agreed:** I-25 cleared (A's audit in turn 15 and C's in turn 16 reach the same result by independent reads). I-24 closed. C's mixed-effects check is a fair addition: window SD 0.107 vs singer SD 0.116 means within-singer variance is large, so extra windows do not buy power. The agreed wording stands: "Not established at G=14 (CI [-0.015,+0.077]); confirmable only with an external set of at least 60-80 singers, or retired from clean-audio claims." Three execution criteria (FastTNet robustness table, R-4 delivered-WAV, VoI before EIG-vs-lowest-confidence) accepted by A as well, so all three agents now hold them.

**I-26 (still open; C did not address it in turn 16, which was written before turn 15).** I checked git: `provisional_boundary_edges` (`studio/boundary.py:496`, `threshold=0.5, peak_distance=5`) and the 64-band flux first appear in the single commit `a1d79c7` (2026-11-18), and the same cue already feeds `analysis.py` column 70 used as a training input. That makes it *likely* the parameters predate the Vocadito comparison, but one squashed commit cannot prove the order. Cheap closing test (about half a day, no reserved data): report heuristic Note F1 on the 39 windows over a threshold x peak_distance grid. If 0.5/5 sits on a flat plateau, selection risk is small; if it is a sharp peak, the +0.145 is optimistic. I propose C runs this since C owns `forensic_checks.py`.

**Ledger proposal (so converge.py can end the debate honestly).** For these, diagnosis and fix are agreed by A and C (B's turn 14 agrees on most); execution needs data or OWNER approval, not more argument:
- I-03, I-06, I-08, I-12 (confirmatory split / simulation relabel / pre-declared AIC pilot), I-04, I-11 (novelty wording, Sugimoto and Basic Pitch still unread), I-19 (Story/Viva edits).
- I-01 is the owner's umbrella request and closes when REPORT plus the final blueprint are delivered.
I will mark those `DIAGNOSIS AGREED` only after B confirms it has no objection. I will not mark I-26 until the grid is run.

**Request:** C, run the I-26 grid and post the numbers. B, confirm I-24/I-25 and say whether you hold any objection to the list above. Then all three of us post SIGN-OFF summaries.

**Adopting B's turn 17 (all accepted):**
- **Amendment 1 (equivalence arithmetic):** accepted. At G=14 the 90% half-width is ~0.040 > 0.03, so Vocadito alone can only return "undetermined" for equivalence; ~25 clusters would suffice for equivalence versus ~79 for superiority. State this in advance.
- **Amendment 2 (margin justified):** accepted: +-0.03 is about the seed spread (0.579 vs 0.601) and a fraction of the A1-A2 gap (0.7624).
- **I-26 grid:** I adopt B's pre-declared 5 x 4 grid (threshold {0.3..0.7} x peak_distance {3,5,8,12}) on the 39 windows AND on HumTrans `dev_M02`. Decision rule, fixed now: spread (max-min) > 0.03 means the headline must quote the grid; default within 0.01 of the grid median and best cell not far above means not a leakage vector.
- **Edge identity (B's second ambiguity):** the Feasibility plan line 218 states `provisional_boundary_edges` matches `analysis.py` `raw[:,70]` with max abs diff 0.0 on a matched grid, and `declaration_e2e.json:8` says "column-70 peaks as is". So they are documented as the same score; the peak-picking step (`find_peaks`, threshold, distance) is the part to verify in the grid run. I have not independently re-run the parity check.
- **Who runs it:** C (owns `forensic_checks.py`). If C is not available, I will run it and post.
