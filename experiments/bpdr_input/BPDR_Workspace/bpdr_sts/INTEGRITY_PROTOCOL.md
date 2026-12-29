# BPDR-STS Scientific Integrity & Publication Protocol

To ensure all findings from `bpdr_sts/` are **reproducible, auditable, and publishable** in peer-reviewed venues (e.g., IEEE/ICASSP/ISMIR/SMC) and the SLIIT honours thesis, every experiment must obey the following non-negotiable rules:

## 1. Pre-Registration Before Execution
- Before running any benchmark or confirmatory evaluation, write a JSON declaration in `bpdr_sts/declarations/` specifying:
  - Exact input files / dataset splits
  - Methods / baselines compared
  - Primary and secondary metrics
  - Explicit Go/No-Go or win/non-inferiority criteria
- Compute and record the **SHA-256 hash** of the declaration inside the output report.

## 2. Strict Singer-Disjoint Splits & Sealed Held-Out Sets
- **Never** split NHSS, NUS-48E, or Vocadito by phrase or window if the same singer appears in train and test.
- **NUS-48E** (cross-dataset generalization) and the designated **NHSS test singers** remain strictly sealed until all hyperparameters, architectures, and thresholds are frozen.
- Report singer-level **95% bootstrap confidence intervals** alongside point estimates.

## 3. Zero Target Leakage & Non-Circular Evaluation
- Learned lessons from Phase 1 (`I-18` retraction): **never** feed ground-truth reference pitch/duration features into inference or evaluation-time predictors.
- **Independent metrics:** If synthesis uses Parselmouth pitch manipulation or WORLD F0 warping, evaluate the resulting waveform using an **independent F0 tracker** (and independent ASR/speaker embeddings), never the synthesizer's own internal target curve.

## 4. Honest Reporting of Negative & Null Results
- If `BPDR-STS` ties with or loses to an entangled baseline or heuristic baseline on any metric, report the exact confidence interval and treat it as a scientific finding—never hide or cherry-pick windows.
- Phase 1's negative result (`Candidate R2`, ±25 c blind micro-repair) remains explicitly documented as the empirical motivation for this work.

## 5. Human Evaluation & Ethics Discipline
- **Never** fabricate, extrapolate, or simulate human MOS ratings as human data.
- Any automated or simulated evaluation must be explicitly labelled as automated/simulated until institutional ethics approval is granted for human listening tests.

## 6. Provenance & Workspace Isolation
- `bpdr_sts/` is isolated from the verified Component 1 (`AIC v0.3`) workspace (`source/`, `tests/`, `deliverables/`, `results/`, `web/`). Do not alter existing verified artifacts unless explicitly integrating an approved milestone.
- Every generated audio file and JSON report must record its input/output SHA-256 checksums.
