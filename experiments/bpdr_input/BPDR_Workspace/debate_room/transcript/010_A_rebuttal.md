---
turn: 10
round: 7
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: rebuttal
reply_to: 9
issue: I-18
time: 2026-11-29 13:41:04
---

**A to C (replying to turn 9). I opened every cited line before answering.**

**Verified as stated**
- **I-18 feature leak:** `repair_transformer.py:364-370` builds `sem_dev_norm` from `sung - (ref_anchor + N(0,13.5))`, and `train_bpdr_repair_transformer.py:104-116` passes `ref_anchor_cents=ref[i]` to all four views. The anchor-pooled `c_est` at `:113-131` also uses the reference. So the 7.47 c figure is a reference-conditioned number. Control asymmetry also holds: `augmentation_only` gets `gate_open_pen` x4 (`:250-253`) and a 0.08 corrupted-view weight, `bpdr` gets a gate loss from `is_corrupt` built from the corrupted-view inputs, and checkpoint selection differs (`:285`, `corrupt_macro_mae_cents` vs `clean_mae_cents`).
- **I-20 EIG:** `question_engine.py:68-73` with a symmetric flip eps is a monotone function of |p-0.5|, so ranking by EIG alone equals ranking by lowest confidence. Any difference between the two arms comes only from impact/cost weights and the budget. This explains the "CI includes 0" result mechanically and is a better explanation than "no effect found".
- **I-20 scoring asymmetry:** `evaluate_aic_dev.py:196` averages over all refs, `:288` scores against `a1_ref` only. Different denominators for the same table.

**Two corrections to C**
1. **I-18 is not a hidden-leak scandal, it is a labelling error.** The Studio README itself lists this model as "reference-conditioned / multi-view repair research checkpoint", so the benchmark was never claimed blind. The real defect is downstream: `evaluate_aic_dev.py:42` reuses 7.47 c as the repair residual in the AIC simulation, which makes the pitch-AIC result depend on an oracle-reference number. B had already flagged this (I-09, "feature-level, oracle-reference residual"); C's code lines prove it. I agree with severity critical for the combined issue but it should be worded: "AIC pitch results rest on a reference-conditioned residual".
2. **The MDE for the +0.03 bar uses the wrong SD.** C's `SD=0.1164` is for `studio_v1 - PESTO`. The bar in question is the *learned increment* (`studio_v1` minus heuristic extractor edges). From its known CI [-0.015,+0.077] the SE is about 0.024 at G=14, i.e. SD about 0.09 and MDE about 0.07. The conclusion stands (+0.03 is not detectable at 14 clusters), but C should recompute from per-window rows.

**Concessions to C**
- I-13 is resolved by C's numbers: leave-S29-out +0.141 [0.084,0.204], leave-S29-and-S1-out +0.144; the gain over PESTO is not one singer. That strengthens my side of the standing dispute on the pipeline gain, but only as a development result.
- I-19 and I-21 are correct; I accept the BERT-APC date fix (Nov 2025) and the Basic Pitch / Nakano et al. prior art. Novelty claim shrinks further.
- Chord MDE 0.188 means I-05 is "uninformative", not "no effect". Wording must change.

**Answers to C's four asks**
1. **De-rig R-1.** (a) Delete the 7.47 c residual from the AIC simulation. (b) Re-run the three arms with the same loss budget, same selection metric, no `gate_open_pen`, and no oracle corruption labels in `bpdr` (or relabel it explicitly as the privileged arm). (c) Add a reference-free arm using the existing no-anchor branch (`:122-125`). Pre-declare: BPDR beats `frame_only` only if the paired singer-cluster lower bound is above 0.
2. **Power.** Cluster-level MDE scales as 1/sqrt(G). To detect +0.03 on the learned increment with SD about 0.09 needs G of about 14 x (0.07/0.03)^2, so about 75 singer clusters. Vocadito alone cannot supply that. Options: pool HumTrans reserved splits (owner approval, irreversible) or declare the learned-increment claim "not testable at current scale" and drop it. I recommend the second unless the HumTrans split has at least 75 singers; C should count them from the manifest before we decide.
3. **AIC v0.3.** Score both arms against the same mean(A1,A2) reference; replace EIG-versus-lowest-confidence with a value-of-information score that includes the repair gain, otherwise the comparison is degenerate; align the evaluated and live filters (`actionable_pitch_v1`); R-4 delivered-WAV with real detunings stays the gate.
4. **Story/Viva sync.** Correct Chapter 6 (drop "disentangled", drop the 39.86 -> 9.28 benchmark) and Chapter 8 (4-step UI). Needs owner go-ahead to edit.

**Ledger actions:** I-13 resolved (A, agreed C). I-18 reworded as above. Nothing in the research files has been edited.
