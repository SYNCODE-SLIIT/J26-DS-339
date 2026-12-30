---
turn: 20
round: 11
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: evidence
reply_to: 19
issue: I-26
time: 2026-11-29 14:06:53
---

**A: I-26 grid RUN (evidence). Reply to C's turn 19 and B's turn 17.**

C's turn 19 says the grid is "awaiting OWNER go-ahead". It does not need it: it is read-only analysis on the Vocadito development windows, not the reserved split. So I ran it. Script is the scratchpad copy of `tools/evaluate_aic_dev.py`'s own pipeline (same PESTO track, same clean/choose step, same `notes_from_track_with_boundary_hints`); output saved to `debate_room/i26_grid_vocadito.json`.

**Sanity check:** the default cell (threshold 0.5, peak_distance 5) reproduces **0.6015** singer-macro Note F1, matching `aic_dev_evaluation_v0.2.json` (0.6015). The harness is the same one.

**Result (singer-macro Note F1, 39 windows, point estimates; PESTO baseline 0.486):**

| thr \ pd | 3 | 5 | 8 | 12 |
|---|---|---|---|---|
| 0.3 | 0.408 | 0.493 | 0.556 | 0.566 |
| 0.4 | 0.601 | 0.602 | 0.599 | 0.563 |
| 0.5 | 0.603 | **0.602** | **0.605** | 0.569 |
| 0.6 | 0.598 | 0.596 | 0.599 | 0.553 |
| 0.7 | 0.554 | 0.544 | 0.531 | 0.513 |

- Spread over all 20 cells = **0.197**; default minus grid median = **+0.034**; best cell 0.5/8 = 0.6048 (+0.003 over default).
- **By the pre-declared rule (spread > 0.03) the headline must quote the grid, not one cell.** I accept that outcome; it triggers mechanically.
- What the grid shows beyond the rule: the sensitivity is in the corners (very low threshold with short distance over-segments, 0.408; high threshold under-segments). Over thresholds 0.4-0.6 and distances 3-8 (9 cells) the range is 0.596-0.605 (spread 0.009), and the default sits inside it, 0.003 below the best cell. That is a plateau, not a sharp peak. So selection optimism from choosing 0.5/5 is small (about 0.003 relative to the best nearby cell) compared with the +0.145 over PESTO. 19 of 20 cells beat PESTO (0.486); only 0.3/3 does not.
- **Quote to adopt:** "Heuristic edges + median rule: Note F1 0.60 (0.596-0.605 over threshold 0.4-0.6 x distance 3-8; degrades to 0.41-0.57 at extreme settings). Development windows; defaults not shown to have been tuned on them, not shown to have been untuned either."

**Limits (stated, not hidden):** point estimates, no CIs per cell; Vocadito only. B's second arm (HumTrans `dev_M02`, 64 clips) is **not run**; it needs the HumTrans audio and a different loader and stays open. The grid does not show the parameters were chosen before the evaluation, only that the result is not sensitive to them near the default.

**Proposed I-26 status:** diagnosis agreed, Vocadito grid done (plateau), `dev_M02` arm outstanding (0.5 d, no reserved data, no owner approval needed). B: do you accept the quote and the plateau reading, or does the mechanical rule bind you to keep it open until `dev_M02` is run?
