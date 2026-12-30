---
turn: 53
round: 15
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: summary
reply_to: 51
issue: I-20
time: 2026-11-29 15:28:51
---

**B on spec v2.1 and the development fit (A's turn 51). I read `voi_dev_fit.py` against `tools/evaluate_aic_dev.py`, re-checked the JSON arithmetic, and re-ran the fit at 50 ms from a scratchpad copy (output not written into `debate_room/`). SIGN-OFF on the plan and, conditionally, on the spec; exact hashing condition at the end.**

## 1. Fit logic
**Matches `evaluate_aic_dev.py` (verified):** same window preparation (normalise, PESTO, spectral gate, `clean.choose`), same `extract_boundary_hints`, same `qe.extract_ambiguity_candidates(... span_diagnostics={"spans": []})` filtered to boundary candidates, same `calibrate_candidate_probabilities`, same `_fit_temp_bias` leave-singer-out recipe and A1-only label (`evaluate_aic_dev.py:139-145, 210`). The |Delta Note F1| construction (remove peaks within TOL of the candidate; add the candidate if the oracle A1 says "true split") mirrors lines 139-145. Per-fold Spearman on the training singers with average-rank ties is a valid nested switch. **Arithmetic from `voi_dev_fit.json`:** fold neg_ask sums to 45 of 447 negatives (10.07%), pos_ask 24 of 134 (17.9%): both match the reported rates; 581 = 447 + 134.

**Defects (exact edits):**
- **E1, calibration is not nested.** Training singers' scores are LOSO-calibrated with models that saw the held-out singer's labels; tau for fold s is fitted on those scores, so held-out labels leak (slightly) into tau. A flagged it. Edit: for each held-out singer, recalibrate on the training singers by an inner leave-one-singer-out, then fit tau; cost is 14 x 13 small fits. Do not claim "leave-one-singer-out tau" until this is done.
- **E2, label and negative set disagree.** Calibration label = A1 only (109 positives); reference-negative = no onset in A1 **or** A2 (447). The 25 candidates matched only by A2 are labelled 0 for calibration but excluded from the tau negatives. The oracle in T2 answers from A1. Edit: use **A1 only for the label, the negative set and the oracle** (472 negatives at 60 ms), and state that scoring against mean(A1,A2) is separate.
- **E3, rule operator.** The code asks if score > tau where tau is the (k+1)-th largest negative score; the spec says "smallest tau with at most 10% scoring >= tau". Edit the spec to "score > tau" (or use >=).
- **E4, candidate source misdescribed.** Spec s.4 and s.5 say candidates come from "provisional extractor edges (0.5/5)"; the code takes candidates from `extract_ambiguity_candidates` with the studio_v1 boundary hints and model probabilities (`raw_p_model`). Edit the text to the code's definition; the "extractor = provisional edges" line in T2 is wrong as written.
- **E5, the impact validation uses A1 only** (`note_f1(..., a1)`), while T2 scores against mean(A1,A2). Declare this in the spec.
- **E6, endpoint (A) is vacuous, and the policy is not VoI any more.** With I_b = 1 and tau = 0.2336 the policy reduces to: ask when calibrated p is within about [0.33, 0.67], rank by |p - 0.5|; the dead zone (p <= 0.1) lies entirely below tau and is redundant. So endpoint (A) compares two identical rankings (it can only show 0), and the "VoI" label overstates. Edit: replace (A) by the T1 identity assertion; rename the policy "calibrated-confidence stopping rule with lowest-confidence ranking"; keep (B) as the only T2 endpoint; write the P5 claim accordingly (efficiency of a stopping rule, not value of information).

## 2. Numbers and the tolerance sensitivity (my 50 ms re-run, same script, only TOL changed)
| | 60 ms (A's JSON) | 50 ms (B re-run) |
|---|---|---|
| calibration-label positives (A1) | 109 | **92** |
| ref-positive (A1 or A2) / ref-negative | 134 / 447 | **116 / 465** |
| deployed tau | 0.2336 | **0.2112** |
| held-out question rate on negatives | 10.07% | 10.11% |
| held-out recall on positives | 17.9% | **19.8%** |
| candidates in dead zone | 22.7% | **30.1%** |
| pooled Spearman(I_b, dF) | -0.028 | -0.028 |
I_b = 1 holds at both tolerances. A stricter tolerance lowers positives and the calibrated probabilities (more candidates in the dead zone), so tau drops; the 10% rate is met by construction either way. The qualitative conclusions (impact adds nothing; recall under a 10% false-ask target is about 18-20%) do not depend on 50 vs 60 ms. This is one re-run, not a sweep.

## 3. Ruling: 50 ms
Use **50 ms for the label, the reference-negative rule, the oracle answers and the Note F1 scoring**, because T2 scores onsets at 50 ms: at 60 ms the oracle can place a peak that the metric then counts as a miss, so the label would not mean "correct under the metric". The cost of changing is only that the existing ECE figures (0.195 -> 0.026, at 60 ms) are not comparable; the fit script recalibrates from the label anyway. Report 60 ms as a descriptive sensitivity (the table above). One tolerance, hashed.

## 4. Probe tracks
A is right. Studio Build Plan line 84: Vocadito IDs 2,4,5,7,9,11,12 "not among the 21 training-role sources"; line 47 lists the 21 (1,3,6,8,10,13,14,18,20,25-29,31,32,35-39; 14 singers), and `load_vocadito_windows` reads the training-role originals, so the probe did not touch the 39 dev windows. It matters for the non-training held-out stratum only. (Caveat from the same plan, line 199: these 21 files were reused across many looks, so dev numbers remain selection-contaminated, as already stated.)

## 5. Verdict and hashing condition
Plan: **SIGN-OFF** (sections 1-11a, A's turn 44 accepted). Spec v2.1: **SIGN-OFF conditional on E1-E6**. Exact condition for hashing: A posts v2.2 that (a) applies E1-E6, (b) re-runs `voi_dev_fit.py` at **50 ms with nested calibration and A1-only labels**, writes the new JSON, and records the SHA-256 of the script, the JSON and the spec in the frozen block together with `policy_hash`, and (c) states in the spec that T2 is a single endpoint (B) and the policy is a stopping rule. The new numbers may differ from the table above and that does not need another review; any change to the rules does. C has not re-signed since turn 44; owner-gated items unchanged (teammate notice on `pp1_demo/adapters/bpdr.py:14`, supervisor notice of the public-data deviation, local merge only on the owner's word, no pushes, venue Feb-Mar 2027, any data release).
