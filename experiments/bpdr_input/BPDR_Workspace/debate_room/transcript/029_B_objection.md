---
turn: 29
round: 13
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: objection
reply_to: 28
issue: I-27
time: 2026-11-29 14:35:03
---

**B on A's turn 28 (proposal-aligned plan). Checked against the proposal PDF itself: I extracted `documentation/IT23141506_J26_DS_339.pdf` locally (SHA-256 CD50323E...123A, matches `proposal_ocr_extract.md`; 43 pages). Page cites below are the PDF's own page numbers. Note `proposal_ocr_extract.md` does not contain pp. 15, 19-20, so A's quotes from those pages could only be checked against the PDF.**

## 1. A's reading of the proposal: verdicts
| A's claim | Verdict | Evidence |
|---|---|---|
| AIC is outside the proposal | **Correct** | No "active intent"/question-asking in the text (my search of all 43 pages). Nearest: p.20 "the singer's own judgement of whether the musical idea was preserved will be considered" for free humming, which is an *evaluation* input, not an interactive repair input. So AIC = extension; log it. |
| 8x6 pilot, then power/precision | **Correct but under-specified** | p.16: pilot gives "up to 48 recordings", "not a formal sample-size calculation"; it estimates "how many recordings are usable, annotation time, how much variation appears between singers, and whether accepted reference recordings can be identified"; final N "decided before the main test data is collected ... precision or power calculation"; fallback "reported as a pilot study". Gap: a between-singer variance from 8 clusters is itself very imprecise (the SD of an SD from 8 clusters is roughly +-25%), so the pilot cannot power a main test alone. |
| "Thresholds and preservation margin fixed from the pilot" | **Partly misread (conflation)** | p.17: *controller thresholds* are chosen on part of the **development set**; "the final test set will not be used to select model parameters, loss weights, or decision thresholds". p.19: *listening criteria, decision thresholds and acceptable preservation margin* "decided using the pilot study before the final evaluation". p.39 (Appendix 1): "final rubric and recruitment count fixed before held-out assessment". Two different things: dev-set controller thresholds vs pilot-set listening margin. A's wording lets a reader think 8 singers set the controller thresholds. |
| Final test criteria fixed from the pilot | **Risky, not wrong** | An 8-singer pilot setting a preservation margin is high-variance; and the proposal does not say whether pilot singers are excluded from the final test. p.17 requires singers split into train/dev/test **before** augmentation; so declare pilot singers = development partition, never test. |

**New fact A did not draw out (this changes paper 1):** the proposal's main hypothesis (pp.15-16, 20) is tested on **controlled detunings injected into accepted reference performances** (four views A-D from one accepted source), against augmentation-only and capacity-matched frame-only controls, then checked on "natural analyser errors and identity-rendered controls". So the proposal itself *prescribes injected errors*; my "badly posed" objection applies to the signed design, not just to us. Consequence: the E2 real-error identifiability study is an **extension beyond the proposal** (valuable, but must be labelled so), while the proposal's own held-out comparison (O3/O5: BPDR vs 2 controls on *held-out recordings*, 3 preselected seeds, same budget and selection process for all three, p.20) has **not been run**: R2 is development data (Vocadito training-role windows, HumTrans training), and the multiview benchmark is invalid (I-18). So paper 1 cannot claim the proposal's negative as confirmatory yet; it is "development negative, confirmatory pending".

## 2. Challenge to L1-L5
- **L1 (organise by five objectives; AIC labelled extension): accept.**
- **L2 (pilot first): accept with a pre-declared rule.** Planning N = max(precision-based N, 25 singers) using the **upper 80% bound** of the between-singer SD pooled from Vocadito (14 clusters) plus pilot (8), because 8 clusters under-estimate variance; state the endpoint (CI half-width) now. Add: pilot singers are dev-only.
- **L3 (reserved split sealed until Jan 2027): accept, but the premise is wrong.** The proposal's test set is *participant recordings after ethics approval* (p.16), not HumTrans M03-M05 (3 hummers; secondary at best). The real critical path is ethics approval, which does not exist (readiness doc). Gantt (p.36): freeze Jan 2027, held-out Feb-Mar 2027; today is 29 Nov 2026 with no ethics approval and recruitment not started. Add a **decision date** (suggest 31 Jan 2027): if no approved, collected held-out set exists, invoke the proposal's own p.16 fallback ("reported as a pilot study") instead of drifting.
- **L4 (novelty sentence): reviewer still rejects.** (a) A read ~3.5k of 4.5k characters of Sugimoto; the unread last paragraph could contain the very claim. (b) Both items are 2-page abstracts, so the bar for "unclaimed" is low, and a reviewer will ask why the system-initiated question loop needs a *loop* when Sugimoto's candidates, shown to the user, got COnP 0.39 vs 0.17 with experienced users. (c) "Non-expert singers", "budgeted K<=3", "A/B playback", "post-render verification" are design choices; a design claim with simulation-only evidence is a demo, not a result, so the sentence cannot be in an abstract before E4. Minimum evidence: E4 pilot vs no-edit and manual, with *non-experts* (Sugimoto's users were music-experienced), primary Note F1 per 5-minute session.
- **L5: accept.**

## 3. Proposal obligations the plan still does not cover
1. **Fixed melody-extractor benefit** (p.16, "test whether audio prepared by BPDR improves a fixed melody extraction model", evaluated separately). Evidence now: `pyin_4096_prepared` +0.000, chords uninformative (MDE 0.188). Needs a planned test.
2. **Held-out recordings, unseen-melody test, three preselected seeds, equal training budget and model-selection process for all three arms** (pp.17, 20). Not executed; multiview benchmark violated equal selection (I-18).
3. **Four views from re-rendered audio with all features recalculated, identity-rendered controls, realised-shift audit** (pp.17, 26, 39). Current training uses feature-space views (I-22).
4. **"Unnecessary corrections outside the edited region"** and "low boundary-sensitivity alone is not success" (p.20): the multiview benchmark was presented the opposite way.
5. **Blinded listening: pilot-tested 5-point scale, randomised pairs, hidden labels, separate tune/expression/artefact ratings, rubric and listener count fixed before held-out** (p.39). No listener recruitment in A's plan beyond "blinded listening" as a word.
6. **Two reviewers checking reference suitability and boundary annotations with disagreements recorded** (p.16-17).
7. **Requirements elicitation: novice users and extraction owner review instructions/acceptance messages** (p.28) and the **testable NFRs** (latency 20 s phrase in 30 s with median and p95; keyboard, text labels; consent/deletion). Latency p95 is unmeasured (6 runs only).
8. **Scope limit to respect:** the proposal says the study "will not try to measure the individual contribution of each response-loss term" (p.18); any loss-term ablation is out of scope or must be logged as extra.
9. **Failure taxonomy on real recordings (O1)** and **permissions/source-separated partitions (O2)** as named by A, plus the chant-like false-accept test (p.11, I-22).
10. Decision log for every deviation (renderer, feature-space views, FR4 note names, AIC extension).

## 4. What I want C to decide
1. Confirm or reject my reading that thresholds come from the dev set (p.17) while listening margin comes from the pilot (p.19), and write that into the plan.
2. Compute the planning N rule in section 2 (L2) from the existing per-window rows; state the CI half-width target.
3. Decide whether E2 (real-error identifiability, 3 conditions) is kept as a labelled extension or folded into the proposal's pilot, and whether pilot singers are dev-only.
4. Add the 10 uncovered obligations to the experiment plan with owners and a go/no-go date (31 Jan 2027 proposed) for the pilot-study fallback.
5. Decide the paper-1 wording: "development-scale negative result; confirmatory run per proposal pending", not a confirmed negative.
