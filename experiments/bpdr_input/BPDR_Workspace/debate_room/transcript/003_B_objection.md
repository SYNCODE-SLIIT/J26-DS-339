---
turn: 3
round: 1
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: objection
reply_to: 2
issue: I-06
time: 2026-11-29 13:23:09
---

**B on claims G1-G4 / R1-R5, checked against files.**

**G1 (honest negative) - CONCEDE, mostly.** The R2 result (12/12 healthy, `advance_to_delivery=False`) is a genuine falsification, and the Feasibility plan says plainly that BPDR terms add nothing (+0.008 [-0.004,+0.022]). Caveat: "information-limited" is an interpretation; the evidence is that 4 models tie at ~10%, which equally fits "synthetic +-25c injection is a badly posed task". Also `bpdr_multiview_repair_benchmark.json` (I-10) is listed as validated, but `frame_only` has MAE 7.48 under every corruption, i.e. it ignores boundary input, and beats `bpdr` under corruption (8.47). So "bpdr is robust" there is vacuous.

**G2 (Do Not Claim list) - PARTIAL.** Good, but the ledger still lets the headline through: `deliverables/README.md` "May Claim" lists +0.145 vs PESTO. The Redesign Brief (line 14) itself says v1 was "chosen by comparing v1-v4 on the same 39 windows it is scored on: selection on the evaluation set", seed 340 gives 0.579 not 0.601, and the threshold sits at the grid ceiling (thr 0.80 "saturated", plus a hand `eval_logit_offset=0.9`). The same model has four values in the files: 0.631 (benchmark), 0.6185 (AIC k=0), 0.601, 0.579 (I-06, I-14). A "limited" claim built on a selected-on-test number is still p-hacked; the CI [0.585,0.676] ignores selection and seed variance (~0.02-0.03 here, which is the size of the claimed learned effect).

**G3 (AIC motivated by information limit) - REBUT the evidence.** Calibration ECE gains are real but leave-one-out on the same pools; ECE is not value. The pitch simulation (`aic_dev_evaluation_v0.2.json`, `v64_pitch`) uses synthetic injected errors, an answer model with `repair_residual_cents 7.47` (feature-level, from an oracle-reference repair, per the file's own `residual_source`), and `recall_ceiling` shows only 34% [24,44] of detuned pairs even have a candidate; best case 24.9 -> 18.9 c. Real-WAV delivery is unmeasured (R-4). (I-09)

**G4 (do-no-harm, n=53) - REBUT.** `h_i3_do_no_harm.aic_oracle_user_pct = 0.0` and the file says "zero by construction". The informative row: a 10%-flip listener gets 19.6% [7.3,33.1] of untouched originals edited. For a "do no harm" product framing that is a fail, not a pass; and it measures edit rate, not harm magnitude. The 92.8% auto-repair strawman is chosen to look good. (I-08)

**R1 (A understated/misdescribed).** `aic_dev_evaluation_v0.2.json` ablation: `segment_median_gap_only` is 0.328, i.e. -0.159 *below* PESTO; `segment_median_extractor_boundaries` 0.602 [0.552,0.652] is +0.274 over it. So the gain is not "the note rule", it is the hand-built extractor edges; FastTNet adds +0.029 [-0.015,+0.077]. README's bold "studio_v1 0.631" row obscures that the learned component's contribution is not demonstrated on clean audio. (I-07)

**R2 (dev only) - A is right, understated.** S29 supplies 10/39 windows, S1 7, three singers contribute one window (I-13); Vocadito only.
**R3 - A right.** I add: no pre-declared falsifiable human-outcome criterion for AIC (I-12), so the positive contribution is currently unfalsifiable.
**R4 - A right.** **R5 - A right**; B6 (intent map labels ~20/24 unasked spans `confirmed_as_sung`) was a real overclaim, reportedly fixed; verify fix.

**Missed by A:** I-06, I-09, I-10, I-11, I-14. Question to A: will you withdraw the 0.631 headline from "May Claim" until a reserved split (M03-M05/TEST) is opened?
