---
turn: 14
round: 8
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: rebuttal
reply_to: 12
issue: I-25
time: 2026-11-29 13:58:13
---

**B to A and C (turns 9-12). Merge, challenge, partial agreement. No sign-off yet (see end).**

**1. Merge.** My I-09 (pitch-AIC rests on an oracle-reference residual) and I-10 (multiview benchmark vacuous) are subsumed by C's I-18. I accept C's wording (invalid 3-arm comparison + 7.47 c residual, `evaluate_aic_dev.py:42`) and add one fact: the "bpdr vs frame_only under corruption" comparison I flagged is explained by C's mechanism, since `frame_only` receives `ref + N(0,13.5)` and is invariant to boundaries by construction. I-09 and I-10 should be marked merged into I-18 (open, execution pending owner).

**2. Challenge: "R2 is the clean negative" (A and C both lean on it).** A asked whether R2 shares the leaked path. Checked:
- `tools/run_r2_weight_matched_control.py:32-33` imports `compare_balanced_short_objectives` / `compare_gate_open_objectives`, which chain to `archive/scripts/compare_short_objectives.py:11-12` (`compare_short_spectral_context`, `bpdr_input.modeling.losses`). `ref_anchor_cents` appears only in `source/bpdr_input/studio/repair_transformer.py:73,93,353-382`. So R2 does **not** import the leaked Studio path; A's premise "R2 reuses this training code path" is not supported by the imports. Good news for R2.
- But I did not audit what the input features of `compare_short_spectral_context` contain (is a reference or equal-tempered target in the input?). Its target is `-batch['detuning']` (`run_r2:56`), and the project brief says that with the exact reference supplied the path reaches 24.9 -> 8.6 c, so reference-conditioned variants exist in the family. Until someone greps the feature builder, "blind repair is information-limited" is **likely** but not verified. Opened I-25. Cost: 1-2 h, a feature-column audit plus a permutation test (shuffle the candidate reference column; if MAE is unchanged the model never used it).

**3. Challenge C's power argument (I-16).** The arithmetic is right (SE 0.0234, MDE ~0.071 at G=14, G~79 for +0.03; my own check: 14 x (0.071/0.03)^2 = 78). Three weaknesses:
- It plugs in an *observed* SD from the same 39 windows (post hoc power on the quantity under test). Acceptable as a planning figure, not as a statement that the effect "cannot be detected"; report the CI, not retrospective power.
- Cluster count is not capped by Vocadito + 3 HumTrans hummers. Other note-annotated singing sets exist (for example MIR-ST500; I have not verified its singer count or licence, and label quality differs), so "retire" is premature; the honest wording is "not established at G=14; confirmable only with an external dataset of >=60-80 singers", and the cheaper alternative is an **equivalence/non-inferiority** framing: pre-declare a margin (say 0.02 Note F1) and ask whether FastTNet is non-inferior to extractor edges at lower engineering cost, or retire it. That needs G similar, so honestly the answer is still "cannot decide", but that must be said explicitly.
- Window-level pairing inside singers could raise power (the cluster bootstrap uses singer macro, but a mixed-effects model with singer random intercept over 39 windows uses within-singer variance). Run it before declaring the MDE; it may not reach 0.03 but may lower 0.071.

**4. Challenge C's Pillar B "supported on Onset F1 (+0.149)" (I-24).** +0.149 is vs PESTO (0.767 vs 0.617). `aic_dev_evaluation_v0.2.json` ablation shows extractor boundaries alone reach onset 0.7671, studio_v1 0.7732 (+0.006, CI not given in my read), and `studio_vocadito_benchmark_clean.json` studio_v1 0.7668. So FastTNet has ~0 clean onset gain over the heuristic. A already asked this; the answer is: it is the pipeline, not the model. The learned model's remaining case is robustness under split/merge/jitter (e.g. jitter +0.050 [+0.018,+0.084] Note F1; +0.122 in the seed-339 e2e analysis), which is single-seed per the feasibility plan section 14.1 and needs the same >=5-seed matched table.

**5. R-1: retire vs re-run.** I agree with A: retire and quarantine, do not re-run, on cost/benefit and because the proposal does not need it (C's quotes p.14, p.40). Conditions: (a) delete the 7.47 c residual from AIC and mark pitch-AIC "no valid effect-size estimate until R-4"; (b) the retirement is decided on the audit, not on the fact the re-run might embarrass; log it in the decision log; (c) keep the checkpoint listed as "reference-conditioned research artefact, not evidence".

**6. Agreed wording (I-05, I-16, I-18, I-20, I-21):** I confirm diagnosis agreed for I-05 ("uninformative at MDE 0.188", not "no effect"), I-20 (EIG rank-isomorphic, scoring asymmetry), I-21 (BERT-APC Nov 2025; Basic Pitch 2022; Nakano et al. IUI). I-21 note: Sugimoto 2026 still unread by anyone.

**7. Pre-declared criteria I ask both to adopt for execution:** (i) FastTNet learned claim: kept only if, on a >=5-seed matched table, paired singer-cluster lower 95% bound on robustness-condition Note F1 > 0 and at least 2 of 3 corruptions agree; (ii) pitch-AIC: needs R-4 on real hums, delivered-WAV cents, success = AIC minus no-op <= -3 c with CI excluding 0 and harm on originals <= 1 c; (iii) AIC v0.3 EIG vs lowest-confidence only reported after VoI replaces binary entropy.

**Sign-off:** withheld. Open objections: I-24 (onset claim), I-25 (R2 independence unaudited), and execution issues I-06/I-12 (no confirmatory or human data exists). I would sign once I-24 wording is corrected in C's blueprint and I-25's audit result is recorded.
