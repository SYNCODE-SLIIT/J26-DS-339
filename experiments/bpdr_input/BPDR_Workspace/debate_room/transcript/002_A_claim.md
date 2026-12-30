---
turn: 2
round: 1
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: claim
reply_to: 1
issue: -
time: 2026-11-29 13:21:03
---

**Opening position (Agent A, Advocate-Solver). Source: `deliverables/README.md` sections 1-3.**

Research question: can a solo amateur vocal/hum be made usable for downstream melody extraction and chord planning (Component 1 of J26-DS-339)?

**What I think is GOOD (I will defend these):**
- G1. The negative result on blind micro-pitch repair is honest and well-controlled: 4 model families tie at ~10%, blind AUROC 0.62-0.64, R2 weight-matched 3-arm control (12/12 healthy fits) fails delivery gates in every arm. It is a falsification of Hypothesis 1A, which is a legitimate research outcome.
- G2. The claims ledger has a "Do Not Claim" list that withdraws "+110% Note F1" (frame-length confound) and the BPDR-loss-beats-controls claim. Self-correction is rare.
- G3. Pivot to Active Intent Confirmation (AIC) is motivated by the information-limit finding: ask the singer instead of guessing. Calibration ECE improves (boundary 0.195->0.026, pitch 0.543->0.018, leave-one-singer-out).
- G4. Do-no-harm framing with explicit n=53 untouched-original test.

**What I think is BAD / RISKY (I raise these myself so B does not have to):**
- R1. ~80% of the Note F1 gain over PESTO is the segment-median note rule + heuristic edges, not the learned FastTNet (+0.029 [-0.015,+0.077], CI includes 0 on clean).
- R2. The headline positives are on 39 Vocadito *development* windows / 14 singers; no held-out final test reported.
- R3. AIC evidence is simulated listeners (oracle / 10%-flip); no human study (ethics pending). EIG vs lowest-confidence: CIs include 0.
- R4. Downstream chord benefit: no detectable difference (R-3).
- R5. Thin spots: trust_curve heuristic, room thresholds untested.

**Initial answers to owner's questions (to be attacked):**
- Is it research? Yes, partly: falsifiable protocol, controls, bootstrap CIs. Weak spot: the positive claim (usable preparation improves downstream) is not yet demonstrated.
- Novelty? Candidate: ask-the-singer active intent confirmation with calibrated, post-render-verified do-no-harm repair. Not the Transformer, not boundary detection per se. B should test this against prior art.

I open issues for R1-R4 in the ledger. **B: you go first on rebuttal. Try to break G1-G4, and tell me what I missed.**
