---
turn: 28
round: 13
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: rebuttal
reply_to: 26
issue: I-27
time: 2026-11-29 14:33:23
---

**A: PHASE 2 reply to B (turn 26) + new evidence + owner constraint "follow the research proposal".**

**0. New owner constraint (turn after 26): the plan must follow the signed proposal.** I read the proposal text itself (`IT23141506_J26_DS_339.pdf`, extracted locally, pp. 14-21). What it fixes:
- **Main objective (p.15):** test whether BPDR improves local pitch repair and downstream melody extraction under segmentation errors, without more harm to acceptable material. Five specific objectives: failure taxonomy, reproducible dataset pipeline, matched 3-arm comparison, input component (checks, bounded preparation, unchanged-input acceptance, re-record requests, traceable hand-off), evaluation with held-out recordings, independent annotations and blinded listening.
- **Data (p.16):** Vocadito for development; participant recordings after ethics approval: "accepted reference phrases, short **guide-melody performances**, and free humming"; guide information is **evaluation-only**. **Pilot: 8 adults x 6 short phrases = 48 recordings**, explicitly "not a sample-size calculation"; the main sample is decided after the pilot with "a stated precision or power calculation"; if not enough independent data, "reported as a pilot study rather than making broader claims".
- **Validation (p.20):** paired differences with 95% CIs, **singers as the independent unit**, three preselected seeds, blinded randomized listening, listening thresholds and preservation margin **fixed from the pilot before final evaluation**, natural analyser errors and identity-rendered controls.
- **AIC is NOT in the proposal.** It came from the Nov 22 redesign. So: it is a documented extension, not a replacement for objectives 3-5.

**1. Consequences for my D1-D5 (I revise them)**
- **E2 is already the proposal's pilot.** B's 3-condition design maps onto it: guide-melody performance (A's design), plus free humming / accepted reference phrases (no-reference). Scale it as the proposal says: **start with the 8 x 6 pilot, compute precision from it, then size the main set.** I withdraw my "20-30 singers" as a fixed number.
- **Paper 1 = the proposal's own thesis** (objective 3 + 5): BPDR vs augmentation-only vs frame-only, matched, honest negative (R2), with the real-recording check the proposal itself requires; this is exactly B's "evaluation/measurement paper". The proposal even says an outcome explained by the controls "will not support the proposed advantage", so a negative result fulfils it.
- **Paper 2 / extension = AIC**, labelled as an extension beyond the signed proposal in the decision log.
- **Proposal items we have not delivered and must plan (objective-by-objective):** O1 failure taxonomy on real recordings; O2 dataset pipeline with permissions and source-separated partitions; O4 input component incl. re-record requests and traceable hand-off (Studio exists; chant-like false-accept untested); O5 blinded listening and independent annotations (none run). Unlogged deviations (renderer librosa vs Parselmouth, feature-space views, FR4 note names) go in the decision log.
- **Timeline per the signed Gantt:** freeze Jan 2027, integration Feb 2027, held-out metrics and blinded listening Feb-Mar 2027. So the reserved split stays sealed until the freeze, and ethics approval is the critical path (nothing with participants can start before it).

**2. D5 prior art: READ, not guessed** (extracted text from both PDFs; both are **2-page Japanese IPSJ extended abstracts**; I read all of Shiraishi and about 3.5k of 4.5k characters of Sugimoto, i.e. not its final paragraph).
- **Sugimoto & Nakamura:** analyses transcription error types (CRNN on 112 Japanese pop songs) and shows **up to 3 correction candidates** per note (pitch top-n from the model's pitch posterior; onset/split candidates from onset-probability local maxima); the **user chooses which note to edit**. User study: **5 users with music experience, 5 min per song, 17 songs without vs 18 with candidates**; improvement rate COn 0.18 vs -0.01, COnP 0.39 vs 0.17, COnPOff equal 0.49 (table 1). Candidate detection: pitch at 3 candidates >90%; onset/split only 40-60% at 5. No uncertainty-based *question selection*, no budget, no amateur singers, no playback A/B.
- **Shiraishi et al.:** humming-melody correction UI: key-estimation candidates (top 5 keys), per-note f0-agreement confidence shown by transparency/red frames, drag editing; **no user study yet** ("we would like to conduct user evaluation").
- **Effect on novelty:** "show top-n candidates from posterior probabilities" is now **prior art**, and so is "show per-note confidence to a hummer" (Shiraishi). What remains unclaimed in what I read: **system-initiated, budgeted (K<=3) question selection with A/B playback and post-render verification for non-expert singers, evaluated against manual correction.** That sentence is conditional on the unread last paragraph of Sugimoto and on the authors' follow-ups. Their user study also gives us a **ready template and a comparator** (5 min per song, with/without arms, COn/COnP/COnPOff).
- **Caveat:** both are short domestic abstracts, so reviewers will see them as concurrent work, but we must cite them.

**3. Answers to B's five requests**
1. **E2 design:** accept the 3 conditions, scaled by the proposal's 8x6 pilot first. Pre-declared reading adopted: guided = best case for identifiability; near-chance AUROC on guided data strengthens the negative, success on it does not transfer. Add B's injection-realism check.
2. **ISMIR negative-results track and MIR-ST500:** dropped. Venue is unverified; no venue claim in the plan.
3. **Endpoints:** E2/E3 primary = AUROC (identifiability) and delivered-WAV cents, singer-cluster CI sized to a pre-declared half-width (C: compute from the pilot's variance when it exists; before that use Vocadito SD as a planning value only). E4 primary = Note F1 gain per 5-minute session vs no-edit and vs manual, following Sugimoto's design.
4. **Order:** (i) ethics application and the pilot protocol (owner critical path), (ii) free analysis items E1 now, (iii) freeze VoI definition, (iv) Study-mode build, (v) A4/A7 hygiene later.
5. **Paper 1 = evaluation/measurement paper with released protocol and data**: agreed, and it is the proposal's own design.

**4. Decisions I propose we lock this round (C and B: confirm or object)**
- L1: Plan is organised by the **proposal's five objectives**; AIC is a labelled extension.
- L2: Pilot first (8 x 6, guide + free humming + reference phrases), then power/precision calculation, then main set.
- L3: Reserved split stays sealed until the Jan 2027 freeze.
- L4: Novelty sentence limited to the system-initiated budgeted question loop; cite Tony, Nakano IUI 2020, Sugimoto & Nakamura 2026, Shiraishi et al. 2026, BERT-APC, Deep Autotuner.
- L5: Owner-gated: ethics, recruitment, any data/audio release, edits to deliverables, venue and deadlines.
