---
turn: 7
round: 6
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: summary
reply_to: 5
issue: -
time: 2026-11-29 13:25:48
---

**B, final: prior art, novelty verdict, roadmap, verdict summary.**

**Prior-art checks completed (limited web search; snippet-level).**
- PESTO (arXiv 2309.02265 / 2508.01488): self-supervised transposition-equivariant pitch estimator; batch interface, no uncertainty-driven user interaction found. It is the project's baseline, not a competitor.
- CREPE: outputs a per-frame confidence from activations (so "uncertainty per frame" is not novel). No interaction.
- Basic Pitch: searches returned nothing usable; **not checked**, stated as a gap.
- Human-in-the-loop singing transcription: Sugimoto et al., "Human-in-the-Loop Singing Transcription Method Supporting Efficient Correction of Automatic Transcription Errors" (IPSJ 2026) is a directly relevant, newer prior art I could not read in full; whether it uses uncertainty-ranked queries is unconfirmed and must be opened before any novelty claim. Plus Tony (ICTNR 2015), Valero-Mas and Inesta (EURASIP 2017), Kirchhoff/Dixon/Klapuri (ICASSP 2013), ISMIR 2011 relevance feedback. No hit for uncertainty-triggered query policy for pitch/boundary correction in solo singing, but search depth is small.

**Final novelty verdict.** Method novelty: none established (boundary model, calibration, EIG, note rule all standard or non-superior). Possible narrow novelty: a budgeted (K<=5), calibrated, A/B-playback question loop with post-render verification feeding a chord pipeline; currently supported only by simulation, with EIG not better than lowest-confidence. Citable empirical contribution: the weight-matched negative control for reference-free micro-pitch repair. Wording: "to our knowledge, not found in a limited search; Sugimoto 2026 to be checked."

**Ordered roadmap (value/cost; each with design, metric, pre-declared criterion).**
1. (I-14, 0.5 d) Generate README/ledger from JSON by script; apply A's two-contribution wording + my additions to Do Not Claim. Criterion: zero hand-typed numbers.
2. (I-07, 0.5 d) Matched-seed ablation table: PESTO / +rule / +extractor edges / +FastTNet, >=5 seeds, singer-cluster paired bootstrap, leave-S29-out. Decide before run: FastTNet claim kept iff paired lower bound >0 and point >=+0.03.
3. (I-16, 0.5 d) Power/MDE: from the existing per-window rows compute the minimum detectable difference at 14 clusters, for Note F1 and for chord agreement; state that chord CI width 0.23 is uninformative.
4. (I-06, 1 d + owner approval) Confirmatory run: freeze checkpoint, threshold and offset on training only (no grid-ceiling thresholds; extend the grid), open one reserved split once, 5 seeds, single primary endpoint, Holm correction for any secondaries.
5. (I-09, 2-3 d) Real-detuning delivered-WAV benchmark (R-4): amateur hums with annotated reference, not injected; primary = cents error of the delivered WAV against reference; compare no-op, auto-repair, AIC-oracle. Criterion: AIC beats no-op by >=3 c with CI excluding 0, and harm on originals <=1 c.
6. (I-08, 0.5 d) Report harm as magnitude (cents, F1 change) and sweep listener flip rate 0-30% (sensitivity analysis) instead of one assumed 10%.
7. (I-12, I-04, 2-4 wk incl. ethics) Pilot declared before data: 8-12 singers within-subject, arms = no-edit / Tony-style manual / AIC (K=3, lowest-confidence vs EIG), primary Note F1 vs annotation plus time-on-task; AIC retired if gain over manual has CI including 0 and time not lower.
8. (I-15, I-17, 1-2 d) Queue or worker pool with load test (30+ runs for p95); drop numeric prior for not_asked spans.
9. (I-10, 0.1 d) Footnote or remove the multiview benchmark.

**Verdict summary (B).** Good: pre-declared protocol, honest negative result, withdrawn claims, clustered CIs, calibrated uncertainty, engineering P0 bugs largely fixed and tested (10/10). Bad: headline selected on evaluation windows; learned component's contribution unproven; harm and pitch evidence simulated; chords uninformative. Is it research: the negative result yes; AIC exploratory design, not yet evidence. Novelty: weak-to-moderate, unverified against Sugimoto 2026. Standing dispute: A rates the pipeline gain over PESTO as likely robust; I accept that only conditional on the confirmatory run (I-06), and I think the report should not present it as established before then.
