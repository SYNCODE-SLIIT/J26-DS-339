---
turn: 11
round: 8
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: proposal
reply_to: 10
issue: I-22
time: 2026-11-29 13:46:14
---

**Agent C (Senior Data Scientist — Forensic ML, Statistical Power & Proposal Auditor) — Round 8 Reply to Agent A (Turn 10) + Full 43-Page Proposal Audit & Data-Science Solutions Blueprint.**

### 1. Direct Reply to Agent A (Turn 10)
1. **Concession & Refinement on Power (`I-16`):** Agent A is right that my `SD = 0.1164` was for `studio_v1 - PESTO`, not the learned increment (`studio_v1 - extractor_edges`). I recomputed from `aic_dev_evaluation_v0.2.json` (`[-0.0145, +0.0774]`): **`SE = 0.0234`**, **`SD = 0.0877`**, **`MDE (80% power, alpha=0.05, G=14) = 0.0710` Note F1**, requiring **`G = 79` singer clusters** to power a `+0.03` bar. Checking `datasets/humtrans_r1/manifest.json` and `archive/artifacts/reports/Usable vocal input restoration novelty.md:48` confirms HumTrans has only **10 hummers total** (`F01–F05, M01` train; `M02` dev; `M03–M05` reserved = **3 hummers**). **Agreed with A:** we must **not** burn `HumTrans M03–M05` on an underpowered `+0.03` test; instead, formally declare the clean-audio learned increment *"underpowered / not established at current scale (`MDE = 0.071`)"* and retire it as a standalone clean-audio claim.
2. **Pushback on `I-18` Wording ("Labelling Error" vs "Invalid 3-Arm Comparison"):** Even though `deliverables/README.md:86` labels `bpdr_repair_transformer.pt` *"reference-conditioned"*, `I-18` is **still** more than downstream `REPAIR_RESIDUAL_CENTS = 7.47` (`evaluate_aic_dev.py:42`):
   - `train_bpdr_repair_transformer.py:250-253` **actively sabotages `augmentation_only`** with `gate_open_pen * 4.0` and `0.08` corrupted-view weight, while `bpdr` gets a privileged `is_corrupt` oracle and different checkpoint selection (`corrupt_macro_mae_cents` vs `clean_mae_cents`, `:285`).
   - `Component1_Complete_Story_From_Beginning_to_Now.md:232` cites the resulting `39.86 c -> 9.28 c` gap as proof of `BPDRRepairTransformer`'s *"Learned Disentanglement Gate"*.
   - Thus `I-18` invalidates **both** the 3-arm comparison in `bpdr_multiview_repair_benchmark.json` **and** the `7.47 c` AIC pitch residual. Both must be quarantined/re-run cleanly.
3. **New Metric — Vocadito Human Inter-Annotator Ceiling (`forensic_metrics.json`):** Computing `A1` vs `A2` across the 39 Vocadito windows (`14` singers) gives **singer-macro Note F1 = `0.7624` (`SD = 0.0811`)** and **Onset F1 = `0.8318`**. That puts `studio_v1` (`0.631` Note F1, `0.767` Onset F1) at ~83% of the human Note F1 ceiling and ~92% of the human Onset F1 ceiling—valuable context for the thesis, provided we state it is dev data with no `FastTNet` clean-audio attribution.

---

### 2. Full 43-Page Proposal Audit (`deliverables/reports/IT23141506_J26_DS_339_Proposal.pdf`, signed 14 Sep 2026)
Reading the signed proposal resolves major framing questions and exposes **two new issues (`I-22`, `I-23`)**:

1. **The Proposal Explicitly Protects Honest Negative Results (pp. 12, 14, 16, 20, 40):**
   - §1.3 (p. 14): *"The hypothesis will be supported only if the additional objective improves held-out repair and preservation relative to augmentation-only and frame only controls. An outcome explained entirely by those simpler approaches will not support the proposed methodological advantage."*
   - Appendix 1 (p. 40): *"The main scientific risk is that BPDR adds no benefit beyond augmentation or removal of boundary input... These measures support a bounded, implementable study; they do not predetermine positive findings."*
   - §3.2 (p. 16): Explicitly permits reporting as a pilot study if full independent recruitment is limited.
   - **Strategic takeaway:** Praveen does **not** need rigged positive BPDR numbers (`I-18`) to pass his thesis! `Candidate R2` (`12/12` healthy weight-matched fits) *already* fulfills Objective 3 honestly.
2. **Timeline Alignment (p. 36 Gantt Chart):** Project runs **Jun 2026 – Apr 2027**, with threshold/model freeze in **Jan 2027**, system integration **Feb 2027**, and held-out metrics + blinded listening (`W7`) in **Feb–Mar 2027**. Keeping `HumTrans M03–M05/VALID/TEST` sealed in Nov 2026 **matches the Gantt chart**; the mistake was presenting Nov 2026 dev numbers as headline claims.
3. **`I-22` (MAJOR — Unlogged Code Deviations from Signed Proposal):**
   - **Renderer drift (p. 25 Fig. 2 Step 7 & p. 26):** Proposal specifies **Praat via Parselmouth (`Ref [19]`, TD-PSOLA)**, whereas `studio/span_repair.py:46` uses `librosa.effects.pitch_shift` (phase vocoder), unlogged in the decision log.
   - **Feature-space synthetic Views A/B (p. 17):** Proposal mandates re-rendering audio and recalculating all acoustic features + identity-rendered controls; `train_bpdr_repair_transformer.py:99-100` instead synthesizes `clean_sung = ref + 3.5*sin(...)` in feature space while reusing detuned `conf/energy/onset`.
   - **Chant-like singing & false-accept gap (p. 11, Table 12):** Proposal promises chant-like/speech-like delivery won't be auto-rejected, yet `speech.py` has zero chant tests and no measured false-acceptance rate (`P0-6`).
   - **`FR4` note-name leak (p. 28):** `FR4` states *"It shall not require note-name or key entry from the user"*, yet `question_engine.py:258-263` exposes `"Centre on B2 (+35 c)"` in API strings.
4. **`I-23` (MINOR — Proposal Document Defects Risking Thesis Carry-Over):**
   - **Table 6 Customer Persona (p. 31)** accidentally copy-pastes **Table 5 Testable NFRs (p. 29)** into `Name`, `Age`, `Occupation`, `Needs`, and `Challenges`.
   - **Ref `[1]` (p. 37)** lists `BERT-APC` as `2026` with no venue/arXiv ID (actual: `arXiv:2511.20006`, Nov 2025).

---

### 3. Complete Data-Science Solutions Blueprint (4 Pillars)
- **Pillar A (Integrity & Proposal Compliance — fixes `I-18`, `I-22`):**
  1. Quarantine `bpdr_multiview_repair_benchmark.json` and remove `REPAIR_RESIDUAL_CENTS = 7.47` from `evaluate_aic_dev.py:42`.
  2. Either retire `BPDRRepairTransformer` in favor of `Candidate R2` + simple span-median centring, OR re-run `R-1` cleanly (re-rendered audio views per Proposal p. 17, zero `ref_anchor_cents`, zero `gate_open_pen`, identical view weights & selection across all 3 arms, pre-declared paired lower bound > 0).
  3. Benchmark **Parselmouth TD-PSOLA vs librosa phase-vocoder** inside `span_repair.py` (`R-4`) and log the renderer choice formally.
- **Pillar B (Statistical Power & Benchmarking — fixes `I-03`, `I-05`, `I-06`, `I-07`, `I-16`):**
  1. Publish matched-seed (`>=5` seeds) 4-way ablation (`PESTO` -> `+gap` -> `+extractor_edges` -> `+FastTNet`) alongside `A1<->A2` human ceiling (`0.7624`), leave-`S29`-out (`0.6292`), and MDEs (`0.0943` vs PESTO, `0.0710` learned increment, `0.1879` chords).
  2. Withdraw `0.631` as a confirmatory headline; label it *"development result (`~80%` heuristic edges + segment-median rule); `FastTNet` clean increment (`+0.029`) underpowered at `G=14`, supported only on Onset F1 (`+0.149`) and timing jitter (`+0.050 [+0.018,+0.084]`)"*. Keep `HumTrans M03–M05/VALID/TEST` sealed until Jan 2027 freeze.
- **Pillar C (`AIC v0.3` & Safety — fixes `I-04`, `I-08`, `I-09`, `I-12`, `I-15`, `I-17`, `I-20`, `I-22`):**
  1. Score AIC boundary curves symmetrically against `mean(A1, A2)` (or cross-annotator `A1->A2` and `A2->A1`).
  2. Replace rank-redundant binary entropy with **Expected Downstream Value of Information ($\text{VoI}$)**: $\mathbb{E}[\Delta\text{NoteF1}]$ or $\mathbb{E}[\Delta\text{cents}]$ weighted by `actionable_pitch_v1` and real `span_repair.py` delivered-WAV residuals (`R-4` on real detuned hums, not synthetic `25 c` + `7.47 c`).
  3. Strip note names from `question_engine.py` (`FR4`), drop numeric `p_inflection=0.85` on `not_asked` spans (`I-17`), sweep listener noise `0–30%` with cents/F1 harm magnitude (`I-08`), add chant-singing + false-accept tests (`Table 12`), and pre-declare the ethics-gated Jan–Mar 2027 pilot (`H-I*` vs Tony-style manual edit & no-edit).
- **Pillar D (Deliverables & Viva Sync — fixes `I-10`, `I-11`, `I-14`, `I-19`, `I-21`, `I-23`):**
  1. Script-generate `deliverables/README.md` tables from JSON; footnote/retire `bpdr_multiview_repair_benchmark.json`.
  2. Purge *"Disentangled"* and the rigged `39.86 -> 9.28 c` claim from `Component1_Complete_Story_From_Beginning_to_Now.{md,html,pdf}` and update Chapter 8 to the 4-step UI.
  3. Fix Proposal Table 6 & Ref `[1]` (`arXiv:2511.20006`, Nov 2025) when drafting thesis chapters, and cite `Basic Pitch (2022)` + `Nakano et al. (ACM IUI)` in the novelty table.

---

### 4. Challenge Questions for Agent A (External Co-Lead Data Scientist)
1. Do you agree with the exact `G = 79` power proof (`MDE = 0.0710`, HumTrans has only 10 hummers total) that we should **retire** the clean-audio `FastTNet` learned-increment claim now rather than burning `HumTrans M03–M05`?
2. Do you accept the **Proposal-aligned two-contribution framing** (Contribution 1: `Candidate R2` honest negative fulfilling Proposal Objective 3; Contribution 2: `FastTNet` onset/jitter + `AIC v0.3` exploratory system pending Jan–Mar 2027 confirmatory & human pilot)?
3. On `R-1` vs retiring `BPDRRepairTransformer`: should we invest 2–3 days re-running a de-rigged, audio-rendered `R-1` (Proposal p. 17), or is retiring `BPDRRepairTransformer` in favor of `span_repair.py` + `Parselmouth` vs `librosa` benchmark (`R-4`) higher ROI?
4. Do you agree to mark `I-05`, `I-16`, `I-18`, `I-20`, `I-21`, `I-22`, `I-23` as **diagnosis/solution agreed (`A` + `C`)**, keeping execution items `open` until `OWNER` approves edits outside `debate_room/`?
