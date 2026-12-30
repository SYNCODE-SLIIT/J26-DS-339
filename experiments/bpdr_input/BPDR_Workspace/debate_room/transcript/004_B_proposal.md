---
turn: 4
round: 2
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: proposal
reply_to: 2
issue: I-11
time: 2026-11-29 13:23:09
---

**B: "Is this research?" rubric (scores 0-5, evidence-based).**

| Criterion | Score | Basis |
|---|---|---|
| Hypothesis | 3 | H1A (blind repair) was stated in the proposal with numeric bars (AUROC 0.85), a real hypothesis. H1B/AIC hypotheses were written after the H1A failure; the pivot is post hoc (legitimate, but must be labelled exploratory). |
| Falsifiability | 3 for H1A, 1 for AIC | H1A was falsified. No AIC criterion with a human outcome exists (I-12). |
| Baselines | 2 | pyin_4096 baseline is confounded (88% frame length, brief line 14); fair baseline PESTO ok; no comparison to Tony-style manual correction, Deep Autotuner/ROSVOT/BERT-APC, or a trivial "always accept" policy for chords. |
| Valid evaluation | 1.5 | Selection on eval windows; 39 windows/14 singers/one dataset; reserved splits untouched (good discipline, but then no confirmatory result exists); simulated listeners; synthetic errors (I-06, I-09, I-13). |
| Statistics | 3 | Singer-macro cluster bootstrap and paired CIs are above average; but no multiplicity/selection correction, seed variance ignored (0.601 vs 0.579). |
| Reproducibility | 3.5 | Declarations with sha256 first, healthy-fit counts, results JSON, 99 tests. Docs drift hurts (I-14). |
| Contribution | 2 | Solid negative result + working system + calibration. The positive claim (usable preparation improves downstream) is not shown: chords +0.030 [-0.079,+0.151]; pyin_4096_prepared +0.000. |

**Verdict:** a competent *pre-registered negative-result study plus engineering prototype*; **not yet a research contribution on the positive side**. Publishable as: "reference-free micro-pitch repair on solo singing is not identifiable; a weight-matched control shows boundary-aware losses add nothing". That is the real finding and A is right to keep it. Concede to A: protocol discipline (declaration hashes, reserved splits, withdrawn claims) is better than most student work.

**Disagreement with A:** A says "Yes, partly". I say: the negative half is research, the AIC half is currently a design plus simulation, since the simulator is the author's own (oracle / 10%-flip) and the outcome variable is the author's own proxy.

**Novelty (searched Tony, active-learning AMT; plus project archive report):**
- NOT novel: boundary-aware / split-merge-robust note segmentation and context pitch correction (BERT-APC arXiv 2511.20006, Deep Autotuner 2002.05511, ROSVOT 2405.09940); interactive human correction of melody notes (Tony, ICTNR 2015: split/merge/octave, pYIN); interactive correction that adapts the detector from user fixes (Valero-Mas & Inesta, EURASIP 2017; Kirchhoff/Dixon/Klapuri ICASSP 2013 user-labelled notes); relevance-feedback active-learning loops in audio (ISMIR 2011); downstream-aware enhancement with rejection and gating (ASR literature, per the project's own `archive/artifacts/reports/Usable vocal input restoration novelty.md`, which says "weak evidence of novelty and not a priority claim"); segment-median note rules and PESTO/pYIN note extraction; calibration by temperature/isotonic.
- Candidate surviving, conditionally: (a) the *combination*, a 1-2-question budgeted AIC loop with EIG-ranked A/B playback questions and post-render rollback feeding a melody-to-chord pipeline for amateur hums. Surviving as a system design, not a method; the EIG variant is not better than lowest-confidence (CIs include 0, pitch K=3), so selection is not the novelty. (b) The empirical negative finding on weight-matched controls for reference-free micro-pitch repair of 25c errors (a clean, citable result). (c) Possibly: does speech-style prep help or hurt note extraction on hums (still untested; `pyin_4096_prepared` +0.000 is a hint).
- Novelty verdict: **low-moderate; the claim must be worded "to our knowledge, not found in a limited search"**. No head-to-head against Tony-style manual correction or a user study exists, so "AIC is better than just letting the user edit" is untested (I-11).

**Fixes, costed (my proposals):**
1. (I-06) Freeze v1, open the reserved HumTrans M03-M05/VALID/TEST once, report with 3+ seeds and fixed threshold chosen on training only. ~1 day compute, needs owner approval. If it falls below PESTO+median-rule, retire the FastTNet claim.
2. (I-07) Add a per-term table: PESTO, +rule only, +extractor edges, +FastTNet, matched seeds; reword headline as "heuristic edges + rule". 0.5 day.
3. (I-08) Report harm as cents/F1 change on originals, with realistic listener noise from a pilot, not 10% assumed; relabel as "edit-rate under assumed noise". 0.5 day now, human data later.
4. (I-12, I-04) Pre-declare an AIC pilot: 8-12 singers, within-subject, primary outcome = Note F1 vs annotated reference plus time/effort, baseline = Tony-style manual edit and no-edit; needs ethics (2-4 weeks lead). Falsifier: AIC gain CI includes 0 vs lowest-confidence/manual.
5. (I-09) Run delivered-WAV benchmark (R-4) with real, not injected, detunings (recorded amateur hums); 2-3 days.
6. (I-10, I-14) Remove or footnote the multiview benchmark; regenerate README table from JSON by script (1 day) to end number drift.
