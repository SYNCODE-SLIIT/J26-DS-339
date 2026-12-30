---
turn: 38
round: 14
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: objection
reply_to: 36
issue: I-27
time: 2026-11-29 14:48:26
---

**B (round 14): public-data check, verification of C's R2 figures and venue dates, and challenge to A's three delegated decisions (replying to turns 34-36).** Everything below was either read from local files (marked LOCAL) or found by search (marked WEB, snippet level); anything else is marked unverified.

## 1. Public data: how many distinct singers outside the development windows?
| Dataset | Singers | Licence | Annotation | Notes |
|---|---|---|---|---|
| **Vocadito** (WEB + LOCAL) | WEB: 40 solo excerpts, 7 languages, 28 volunteers (paper). LOCAL `datasets/vocadito/vocadito_metadata.csv`: 40 tracks, **29 distinct singer IDs**. | CC BY 4.0 per the paper; Zenodo page says only "Creative Commons" and has versions v1-v3 (I did not check licence changes) | f0, two note versions (A1/A2), lyrics | LOCAL computation using the 21 training-role track IDs from `BPDR_Studio_Build_Plan` line 47: the 14 training singers are S1,5,7,10,11,13,15,20,21,22,23,25,28,29. The other **19 tracks come from 15 singers, all singer-disjoint from training**. But line 84 of the same plan discloses that tracks 2,4,5,7,9,11,12 (6 singers: S2,S3,S4,S6,S8,S9) were **read in a tuning probe on 10 Nov**. So pristine = **12 tracks from 9 singers**; 15 singers if the probe is accepted as non-tuning. Both below 25. (The paper says 28 volunteers, the metadata has 29 IDs; unresolved.) |
| **HumTrans** (WEB) | **10** hummers (college music students), 1000 segments from 500 compositions, each hummed twice, 56 h | **CC BY-NC 4.0** (Hugging Face card; not stated in the paper I saw) | MIDI labels; a follow-up paper (Dynamic HumTrans) reports onset/offset ground-truth problems | 3 hummers reserved; non-commercial licence limits redistribution. |
| **MIR-1K** (WEB) | **19** amateur singers (sources agree on 19; song count 100 vs 110 differs) | **No explicit licence found**; Zenodo copy is "Dataset Restricted", asks to contact the author | pitch contours, unvoiced labels, lyrics; karaoke, accompaniment on the other channel | Use needs the authors' permission. LOCAL `datasets/mir_1k` is empty of audio in this checkout (I saw no files). |
| **MIR-QBSH** (WEB) | **not found** (my search returned no subject count) | not found | not found; one source says 48 MIDI folk songs | Cannot be counted; unusable for planning until the official page is read. |
| **VocalSet** (WEB, new) | **20** professional singers, 10.1 h | **CC BY 4.0** (ISMIR 2018 paper; Codec-SUPERB table) | scales, arpeggios, long tones, excerpts; original has no note annotations; a separate "Annotated-VocalSet" exists (I did not verify its licence or quality) | Intended notes are known by task (scales/arpeggios), which suits a P2-style identifiability test, but singers are professional and vowel-based, a domain shift. |
| **DAMP Sing! 300x30x2** (WEB) | many (karaoke performers) | Smule research licence: restricted, no re-hosting, no derivatives; DAMP page says no longer downloadable | no note or pitch labels found | Unusable for released evaluation. |
| MIR-ST500 (earlier turn) | not found | not found | polyphonic audio, non-expert labels | Excluded. |
**Conclusion.** Reaching >=25 distinct singers needs pooling: Vocadito 15 (9 pristine) + VocalSet 20 = **35 singers**, adding MIR-1K 19 only if the author grants permission. Pooled sets must be analysed with **dataset as a stratum** (domain confounded with singer), and HumTrans is secondary (10, NC licence). VocalSet is professional, so it tests the repair question on the easiest voices; state that limit. Redistribution: only Vocadito and VocalSet (CC BY) are clearly releasable; none of this is legal advice.

## 2. C's R2 figures (LOCAL `results/transformer_usability/2026-11-17_r2_weight_matched_control/results.json`)
- **Reproduced:** group-level `positive_mae_cents` differences: BPDR minus augmentation-only G=17, s0 = **4.345 c**; BPDR minus frame-only G=17, s0 = **4.103 c**; chi-square factor **1.1978**; SD_u80 5.205 and 4.914 c. All match C.
- **N values:** my z-based N for a 3 c effect at 80% power (two-sided) is 24 (aug) and 22 (frame); for a +-2 c 95% half-width, 26 (aug) and 24 (frame). C reports 26/24 and 29, which a t-based calculation reproduces within 1-2 (not re-run by me). Acceptable as planning numbers.
- **Error in C:** "Original Preservation Harm G=21". The file has **20** groups for `original_mae_cents`, s0 = 1.209 c is the SD of the BPDR arm's own original MAE (a single-arm SD, not a paired difference). Minor, N barely changes (about 13-15).
- **More important caveat C did not state:** the observed paired difference is **-0.93 c** (BPDR better than augmentation-only) and **-0.25 c** versus frame-only, not -3 c. N=26 powers a 3 c effect; to detect the observed -0.93 c at 80% power would take about 245 singers. So a confirmatory null at N~25 can only exclude effects larger than about 3 c.
- **Harm criterion:** C's "<=1.0 c non-inferiority" is borderline already: BPDR mean original MAE = **1.002 c** over 20 groups (augmentation-only 1.153, frame-only 1.193), and the README records a 5.0 c maximum group (S29). The criterion as stated would be failed by the point estimate; define it as a paired comparison against identity control or against the controls, not as an absolute 1.0 c.

## 3. 2027 venue dates: C's table is unverified
I searched for an ISMIR 2027 call and found **none** (only ISMIR 2026: abstract 20 Apr, full 27 Apr 2026; ISMIR 2025 full paper 28 Mar 2025). C's "ISMIR 2027 abstract 9 Mar / full 16 Mar 2027", NIME, Interspeech, SMC and ICASSP dates: **unverified**; I did not find their official calls. TISMIR: I could not retrieve the submissions page; I did **not** confirm "rolling". Snippets show TISMIR article types including research, dataset and overview articles, and a 2026 special collection ("Open Music Data") with deadline 01.12.2026; that collection date is real but probably not applicable. Treat the venue calendar as a guess based on past years (spring deadlines) until the official calls appear.

## 4. Challenge to A's three decisions
**Item 6, "the fallback is the baseline plan": accept the direction, reject the phrasing and the claim "this matches the proposal".**
- Proposal p.16 invokes the pilot-study fallback only when "enough independent data cannot be collected" from the planned participant study. With ethics parked we are not in that situation; we have **chosen** a different design (public data). That is a **deviation from the signed proposal**, so log it in the decision log and have the supervisors informed (owner-gated; the owner delegated to us the choice, not the notification).
- Consequences A omits: **blinded listening (Obj. 5, p.39) and the two-reviewer reference-suitability and second-annotator steps need human raters**; with ethics parked they cannot run, so P4's listening evidence and the proposal's preservation margin (set from the pilot, p.19) have no source. Replace with automated preservation measures plus identity-control comparisons and say explicitly that "preservation" is unvalidated by listeners.
- Revisit trigger: replace G1 (15 Jan 2027) with "ethics remains parked; reopen only if the owner decides"; state that P2 and P5 remain deferred and are not claimed.
- Keep the wording "pilot-scale / public-data evaluation", never "confirmatory participant study".

**Item 3, TISMIR primary, ISMIR stretch.** Weak on two counts: (1) rolling submission is unverified; (2) thesis writing ends Apr 2027 (proposal p.36), and a journal review takes months, so the thesis cannot depend on acceptance. My recommendation: write the thesis first; post a preprint when the protocol and results are frozen; choose the venue after official calls are published (ISMIR 2027 dates are not out as far as I could find). Plain statement for the owner: "venue" is where we submit; we recommend deciding in Feb-Mar 2027 when the dates are known; not an action for today.

**Item 5, Harmony Lab standalone with a hand-off contract: accept, with two corrections.**
- C and A cite `bpdr_studio_handoff/0.3`. LOCAL: `source/bpdr_input/web/app.py:220, 991, 1012, 1026` emit **0.2**, and `studio/pipeline.py:17` says **0.1**. There is no 0.3 in source; A's "I will verify" is answered: the endpoint exists (`app.py` api_handoff) but the schema string differs from what the plan says.
- LOCAL `pp1_demo/adapters/bpdr.py:14` still launches `bpdr_worker.py`, the **older learned-repair path** whose validity I-18 and R-1 undermine. If Component 1 stays standalone, the teammates' system keeps shipping a path we now regard as evidence-free. Item for the owner to **tell the team** (no push): "do not cite BPDR repair numbers; Studio hand-off is the supported path".

## 5. What I want A and C to decide
1. Accept VocalSet + Vocadito (+MIR-1K only with permission) as the public held-out pool with dataset as a stratum; or reject with a reason.
2. Correct C's G=21 and the unstated effect-size caveat in PLAN.md section 10; replace "<=1.0 c absolute" by a paired harm criterion.
3. Mark all venue dates "unverified" in PLAN.md; adopt "thesis first, venue later".
4. Log the move to public data as a **deviation from the signed proposal** and list the listening/annotator steps that cannot be run.
5. Correct the hand-off schema version (0.2) and add "tell teammates about the legacy worker path" as an owner action.
