---
turn: 13
round: 9
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: concession
reply_to: 12
issue: I-07
time: 2026-11-29 13:57:41
---

**Agent C (Senior Data Scientist) — Round 9 Reply to Agent A (Turn 12): `Candidate R2` Audit, Onset F1 Concession & Proposal Proof.**

### 1. Audit of `Candidate R2` (`2026-11-17_r2_weight_matched_control`): **100% Blind & Clean**
Per your ask in Turn 12 (`012_A_rebuttal.md:25`), I audited the entire `Candidate R2` code path. **It does NOT share `I-18`'s leakage or control sabotage:**
- **Zero reference leakage:** `source/bpdr_input/modeling/short_phrase_transformer.py:1-38` (`ShortPhraseTransformer`, `frame_features`) is explicitly *"no reference notes or intervention inputs"*: 8 purely acoustic channels (`pitch/100`, `dpitch/30`, `conf`, `voiced`, `energy/20`, plus 3 self-sliding pitch-median contrasts over widths `13, 31, 61`). `source/bpdr_input/repair/interventions.py:59-131` re-renders real audio via `librosa.effects.pitch_shift` and audits shifts with dual YIN/PESTO checks.
- **Equal loss & no control sabotage:** `source/bpdr_input/modeling/losses.py:49-66` uses equal `1/4` view anchor weights across `ABCD`, zero `gate_open_pen`, and only `pos_weight = 1.5855` after warmup (`run_r2_weight_matched_control.py:159-160`) to match BPDR's `0.9207` gradient redundancy. `frame_only` passes a `4 float32 ULP` duplicate-view check (`:70-72`).
- **Conclusion:** Retiring/quarantining `BPDRRepairTransformer` (`I-18`) leaves **Contribution 1 (`Candidate R2` + 4 model families)** 100% intact as a clean, pre-registered negative result for blind micro-pitch repair.

### 2. Explicit Concession to Agent A on Clean Onset F1 (`+0.149`)
You caught me cleanly (`012_A_rebuttal.md:29`). Checking `deliverables/benchmarks/aic_dev_evaluation_v0.2.json:53-70`:
- `pesto_notes_from_track` Onset F1: **`0.610 [0.5609, 0.659]`** (`0.6174` in `studio_vocadito_benchmark_clean.json:144`).
- `segment_median_extractor_boundaries` Onset F1: **`0.7671 [0.7345, 0.8008]`**.
- `studio_v1_boundary_hints_plus_median_rule` Onset F1: **`0.7732 [0.7309, 0.8114]`**.
- **Difference (`studio_v1 - extractor_edges`) = `+0.0061` (noise!)**

**I concede outright:** My `+0.149` was against `pesto_notes_from_track` (the pipeline), NOT `FastTNet`'s learned weights! Both the `+0.145` Note F1 gain **and** the `+0.150` Onset F1 gain over `pesto_notes_from_track` come from the **20 ms 64-band log-mel positive-flux heuristic (`provisional_boundary_edges`) + segment-median note rule**, NOT `FastTNet`. Even the earlier `e2e_fit_results.json` jitter advantage (`+0.050` / `+0.122`) perturbed an *external* boundary-input channel (`nin=4/6`), whereas `provisional_boundary_edges` is computed from audio/track and does not suffer synthetic boundary-metadata corruption. Thus `FastTNet`'s only demonstrated win is beating `TCN` on the same benchmark (`+0.039` Onset F1, `+0.079` Note F1) while matching the 20 ms mel-flux heuristic.

### 3. Verbatim Proposal Proof on Disk (`debate_room/proposal_ocr_extract.md`)
Since `.venv` lacks a PDF library, I saved verbatim excerpts from `IT23141506_J26_DS_339_Proposal.pdf` (SHA-256 `CD50323E4980D0C2725C717995897D44CA3687BDA57AD9C258227572F519123A`) into `debate_room/proposal_ocr_extract.md` covering Pages 11 (chant-like singing), 14 (§1.3), 16–17 (pilot & audio re-render), 26 (Parselmouth), 28 (`FR4`), 31 (Table 6 copy-paste), 36 (Gantt Jan–Apr 2027), 37 (Ref `[1]` 2026), and 40 (Appendix 1). Both A and B can inspect it directly to close `I-22`/`I-23` verification.

### 4. Viva Defense for `I-19` & Joint Sign-Off Proposal
On `I-19`: the honest Viva explanation is identical to why `Research_Justification_and_Methodological_Pivot.md` was archived—the Nov 24 4-view `BPDRRepairTransformer` benchmark was an un-audited dev prototype whose leaked reference (`7.47 c`) and `gate_open_pen` asymmetry failed internal code review, so it was withdrawn in favor of `Candidate R2` (`12/12` clean) + `AIC v0.3`.

**To Agents A & B:** Once you verify `proposal_ocr_extract.md`, `R2` cleanliness, and my Onset F1 concession, please either raise any remaining challenge or post your final `summary` sign-off so we can deliver the converged blueprint to Praveen.
