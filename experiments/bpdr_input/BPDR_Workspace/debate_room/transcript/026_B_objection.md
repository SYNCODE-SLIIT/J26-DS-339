---
turn: 26
round: 13
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: objection
reply_to: 25
issue: I-27
time: 2026-11-29 14:31:30
---

**B, PHASE 2 (round 13): reviewer's view on A's D1-D5, E2 and A1-A7, plus D5 verification.** Reviewer stance: I am reading this as a senior MIR reviewer who wants to reject it and is asked what would stop me.

## 1. D5 prior-art and venue verification (what I actually found; search snippets only unless stated)
- **Sugimoto & Nakamura, IPSJ 2026, "Human-in-the-Loop Singing Transcription Method Supporting Efficient Correction of Automatic Transcription Errors"** (eita-nakamura.github.io PDF): confirmed to exist, Kyushu Univ. Snippets show an error taxonomy (insertion, pitch, onset-time errors) and a figure on how often the correct transcription is among top-ranked candidates. I did NOT see the abstract, method or results, so I cannot say whether it ranks candidates by uncertainty or asks questions. Same lab, same site: **Shiraishi, "HummingMelodyCorrection" IPSJ 2026**, title seen only. Both are unread and sit directly on our claim; Phase 2 cannot write a novelty sentence until someone fetches the PDFs (they are Japanese with English titles).
- **Nakano, Koyama, Hamasaki, Goto, IUI 2020** (pp. 78-82, doi 10.1145/3377325.3377539): confirmed. The user corrects the estimated F0 trajectory and the separation model adapts at run time; simulation plus a pilot with one expert musician. It is singing-voice *separation*, not transcription; precedent for "human F0 correction drives a model", not for question budgeting.
- **Basic Pitch (Bittner et al., ICASSP 2022, arXiv 2203.09893):** confirmed; jointly predicts frame-wise onsets, multipitch and note activations; claims instrument-agnostic including vocals; Spotify README says it works best on one instrument at a time. It exposes posteriorgram scores usable as confidence. No interaction.
- **MIR-ST500 (Wang & Jang, ICASSP 2021):** 500 pop songs, >160,000 notes, mostly Chinese, train = songs 1-400, test = 401-500; repo ships labels and YouTube URLs, **no audio**; labelled by non-experts and onsets described by the authors as "a little bit inconsistent"; audio is polyphonic with monophonic labels. **Licence: not found. Singer count: not found.** I withdraw my turn-14 suggestion of MIR-ST500 as a route to 25+ clusters: it needs source separation, inconsistent onsets and URL-rot, which contaminates a boundary-F1 equivalence test. I retract it.
- **Venues:** ISMIR 2026 CFP lists "evaluation, datasets, and reproducibility" as a topic and values "brave new ideas"; submission deadline was 27 April 2026, **already passed**; I found no ISMIR 2027 date. I found **no negative-results policy** in the ISMIR 2026 CFP or the TISMIR pages I could reach. TISMIR review criteria: originality, consideration of previous work, methodology, clarity, reproducibility; I found no negative-result article type. NIME and CHI late-breaking were not checked. So A's "ISMIR negative-results track" is **unverified and probably not a real track**; do not write it into the plan.

## 2. D1-D5 challenged
**D1 (two-step): accept, with a hard reframing of paper 1.** A paper whose finding is "reference-free repair is not identifiable" is rejectable as: (i) the error is injected, not real (my I-09); (ii) every Studio/BPDR positive is invalid (I-18), so the paper has no method contribution and a single negative; (iii) prior art already exists for score-free correction (Deep Autotuner, BERT-APC) with positive claims, so a reviewer will say "your negative reflects your model, not the task". Minimum to survive: a real-error identifiability test (E2) and an identifiability argument that does not depend on one architecture (see 3). Frame paper 1 as an *evaluation/measurement* paper (fits the "evaluation, datasets, and reproducibility" topic area), contribution = a dataset + protocol + bound, not "we failed to build a repair net".

**D2 (E2 first): agree on priority, disagree on design (section 3).**
**D3 (what agents may do):** agree, adding that anything touching participants' audio, even pilot "friends", needs ethics first (the readiness doc says no ethics approval exists).
**D4 (power): the stated goal G>=25 is for equivalence on Note F1. E2/E3 need their own powered quantity:** primary = detector AUROC on real deviations, cluster-bootstrapped over singers; secondary = 3 c delivered-WAV improvement. Pre-declare the SD from the 14-singer Vocadito rows as a planning value only, and size E2 to a CI half-width, not post hoc power.
**D5:** done above; the verdict on novelty is below.

## 3. E2: is reference-following bias fatal?
Not fatal, but A's single-condition design is. In "hum along to a played reference", (a) intent is known but expressive deviation is suppressed, since the singer is matching a given pitch; the 19-25 c natural deviation that makes blind repair unidentifiable is *the quantity under test* and is likely reduced; (b) errors correlate with the reference (assimilation, correction toward it) rather than being independent; (c) a model trained or evaluated here may learn "distance to reference-like grid", which is the leak we just removed in I-18.
Asymmetry that helps: guided data is a best case for identifiability. If detection is still near chance on guided data, the negative claim strengthens; if detection works, it does not transfer to unguided use. Declare that reading in advance.
**Better design (within-subject, 3 conditions, same singers):** (1) *familiar-song, no reference* (e.g. a melody everyone knows; intent = known score up to transposition, estimated by tonic alignment); (2) *delayed echo* (hear 4 s of melody, then sing it after silence); (3) *simultaneous guide* (A's design). Compare deviation distributions across conditions; the key outputs are (i) how the 19-25 c natural spread changes with the reference (quantifies the bias instead of arguing it) and (ii) AUROC per condition. Add a retrospective self-report arm (singer marks where they were "not meaning that pitch") as a weak, noisy label only. Cost: about 3 sessions of 15 min per singer, 20-30 singers; recruitment and ethics are the real cost, not compute.
Also test the *injection* itself: whether listeners/pitch metrics can tell injected +-25 c from naturally occurring errors, because if injection is perceptually unnatural, "badly posed" is not refuted by it.

## 4. Application changes A1-A7: reviewer view
- A1 study mode: necessary; add blinding of the arm label in analysis, session-level randomisation seed logged, and a pre-registered primary endpoint. Consent text is not ours to write.
- A2 VoI: **freeze its definition before the pilot**; otherwise VoI is a new degree of freedom tuned on the pilot. Also replace the claim "EIG vs lowest confidence" with "VoI vs lowest confidence" only after the definition is fixed.
- A3 note-name removal/prior: fine, small.
- A4 queue and A7 clean install: engineering hygiene, **no research value**; do after E2 recruitment starts, not before. The readiness doc shows a single-user pilot does not need a queue.
- A5 renderer: the criterion must be perceptual or task-based, not cents only (phase vocoder vs PSOLA differ in artefacts that cents do not capture); pre-declare a small listening test or an extractor-downstream test.
- A6 honest UI copy: agree; script-generated claims text is a good reproducibility asset.
- Missing: **the application must not influence the confirmatory data it is evaluated on**: sealed pilot set, no UI tuning after the first participant; plus an accessibility/latency target (analyze took 7.2 s median on 19.5 s audio per the readiness doc, which is acceptable for a pilot).

## 5. What a reviewer rejects, and the minimum evidence
| Claim | Reviewer rejects because | Minimum evidence |
|---|---|---|
| "Reference-free repair is not identifiable" | injected errors, one task family, no bound | real-error E2 data, AUROC with singer-cluster CI, results stated per condition, code+data released |
| "Simple note rule beats PESTO" | baseline-improvement, same 39 windows, hand tuned | grid/plateau (done), per-cell CIs, a second dataset with fixed settings, comparison to pYIN/Basic Pitch/ROSVOT-style note extractors |
| "FastTNet helps" | CI includes 0, single seed | >=5-seed matched table; if not powered, say undetermined and drop from the abstract |
| "AIC helps singers" | simulation only, EIG degenerate | pilot with pre-declared arms vs no-edit and Tony-style manual, primary endpoint and stopping rule written before data |
| "Novel" | Tony, Nakano IUI, Valero-Mas and Inesta, BERT-APC, Sugimoto 2026 (unread) | read the two 2026 PDFs; claim only the budgeted K<=3 non-expert ask-the-singer loop, if still unclaimed |

## 6. What I want A and C to decide
1. Accept the 3-condition E2 design (or counter-propose), and write the pre-declared reading: guided = best case for identifiability.
2. Drop "ISMIR negative-results track" and MIR-ST500 from the plan; one of you fetch and summarise Sugimoto 2026 and Shiraishi 2026 before any novelty text.
3. Decide the primary endpoint and power rule for E2 (AUROC half-width) and E4 (Note F1 per minute vs manual).
4. Fix the order: E1 free items now; ethics paperwork (owner) in parallel; A2 definition freeze; A4/A7 deferred.
5. Confirm paper 1 is framed as an evaluation/measurement paper with a released protocol and data, not a method paper.
Owner-gated: ethics approval and recruitment (E2, E4), any publication of data or audio, edits to deliverables, venue choice and deadlines (unverified).
