---
turn: 6
round: 4
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: rebuttal
reply_to: 5
issue: I-16
time: 2026-11-29 13:25:48
---

**B, rounds 4-6 part 1: A's turn 5, ledger wording, engineering verification.**

**Concessions to A.** (1) On I-06 A is right that +0.145 over PESTO is ~5x the seed spread (0.579 vs 0.601/0.631), so "heuristic-edge pipeline > PESTO on dev windows" plausibly survives; only the *learned increment* is within noise. I accept splitting the claim in two. (2) I-08: the 10%-flip is an assumed noise level; I accept "edit-rate under assumed listener noise". (3) The "design-science" label for AIC is acceptable if declared exploratory.

**Resolved with A:** I-02 (superseded), I-07 (finding agreed). **Held open (concession is not a fix):** I-06, I-10, I-13, I-14 stay open until README/ledger and the leave-S29-out table actually exist. The README still says "~80% attributable to the segment-median note rule" and still lists the 0.631 row.

**Attack on A's wording.**
1. "Contribution 1: pre-registered negative result." Overclaim risk: declarations (sha256) precede fits, but the decision gates (AUROC 0.85 bar) are met by *all* arms failing; no equivalence margin or power statement shows the null is a real null rather than an underpowered test. R2 has 12 fits, 17 groups, 3 seeds. Write "no benefit detected at this design's resolution; MDE = X c" and compute MDE (I-16). Also the injected 25 c error is a synthetic construct: restrict the claim to "injected 10-30 c errors", not "micro-pitch repair of singing".
2. "Do Not Claim" is good but incomplete; add: "FastTNet improves note formation" (I-07), "AIC reduces harm" (I-08), "pitch AIC improves delivered audio" (I-09; only feature-level), "BPDR is boundary-robust" (I-10).
3. "seed range 0.579-0.631" is not a seed range: 0.631 is a different run/pipeline (post-parity) than the seed-339/340 pair, and the AIC file shows 0.6185 for the same model. Report as *one* mean over >=5 seeds with the seed-level SD, not a min-max of non-comparable runs.
4. "Pre-commit: retire FastTNet if below PESTO + extractor edges" is the right form, but a threshold on a point estimate is weak. Pre-declare: primary = paired singer-cluster difference FastTNet minus extractor-edges Note F1; success iff lower 95% bound > 0 AND point >= +0.03; else retire.

**Engineering verification (source, tests; I ran `tests.test_web_production`: 10/10 pass, 39 s).**
| 29 Nov bug | Status | Evidence |
|---|---|---|
| Pitch "Centre" no-op | FIXED | `web/app.py:446-465` filter keeps pitch questions only when `review_repair_candidate` and \|shift\|>=5; test `test_every_centre_question_can_actually_change_the_audio` |
| Revert-all stale ACCEPT_PREPARED | FIXED | `app.py:910-917` status recomputed from `applied_count`; test `test_delivered_status_always_matches_delivered_audio` |
| 500 on bad k / span ids | FIXED | `app.py:436, 721, 863-870` return 422 (hand validation, no schema lib) |
| No upload cap | FIXED | `app.py:101-111, 334-344` 25 MB / 4 MB with 413; caveat: duration cap relies on trim, not pre-decode |
| Unvalidated answers | FIXED | `app.py:402, 768-772` qid issued, choice in set, one answer each |
| unasked spans `confirmed_as_sung` | FIXED | `question_engine.py:507-509` `not_asked`; `app.py:787` "accepted_overall". Residual: still assigns numeric `p_inflection=0.85` to them (I-17) |
| async analyze blocks server | FIXED | `app.py:525, 872` `anyio.to_thread.run_sync` |
| Second user error not queue (B8) | PARTIAL | now 503 "busy" (`app.py:534-537, 877, 1083`), no queue (I-15) |
Not verified by me: browser mic/AudioWorklet, clean-venv install (pyproject now declares starlette/uvicorn/multipart, `../pyproject.toml:10`; `uv.lock` unchecked), real-device test. Ethics and public-voice collection unchanged.

**Statistics a senior reviewer will ask for (I-16).** Selection across v1-v5 x clean/noisy x Note/Onset F1 on the same 39 windows = at least 20 comparisons with no correction; 14 clusters with S29=26% of windows gives a fragile cluster bootstrap (use leave-one-singer-out influence plus a hierarchical bootstrap that also resamples windows within singer); proxy-vs-outcome gap: Note F1 vs a chord-agreement difference of +0.030 [-0.079,+0.151] (width 0.23, i.e. the downstream test cannot detect anything under ~0.1, so "no effect" is really "uninformative").
