# Phase 5a: plan

**Question:** was the old dataset the problem, and what actually improves melody -> chord prediction?

Everything produced here stays in this folder. Files outside it are only read. The running extraction is not touched; a frozen snapshot of finished songs is used.

## What earlier phases showed
| Observation | Consequence for 5a |
|---|---|
| Models barely beat, or lost to, "always tonic" (Phase 2: 53.6% vs 54.9%) | Every table includes simple baselines, including a chord HMM |
| Validation sets changed whenever the filter changed (e.g. the 284-song compatibility subset) | One fixed validation set. Filters change the **training** set only |
| Changes inside a beat were masked, which removed chord-change supervision | Keep those beats, assign them by occupancy |
| Key was a song-level guess, 48% estimator disagreement | Key model fitted on human-labelled keys, allowed to modulate; tested against human keys |
| Chord-derived key is unavailable for a real solo singer | Also score with a melody-only key |
| Instrumental gap-fill comes from the same model as the chords | Vocal-only input is the main setting; gap-fill is an ablation |
| Genre did not help | Retest with 14 balanced genres and stronger conditioning |

## Data
1. Freeze finished songs; audit quality.
2. Check automatic chords against human Hooktheory annotations for songs in both.
3. Clean at three levels: `loose`, `medium`, `strict` (strict adds melody-chord compatibility, as tried in notebook 05).
4. Common format for new songs, old Jamendo windows and Hooktheory: notes in beats, 12 roots x 7 families, relative-major frame.
5. Artist-disjoint 70/15/15 split by hash, so songs keep their split as extraction grows. Artists in val/test are removed from Hooktheory pretraining.

## Experiments (one factor at a time)
| # | Factor | Options |
|---|---|---|
| A | Dataset | old vs new, same model, each scored on both validation sets |
| B | Cleaning | loose / medium / strict |
| C | Context | 8 / 16 / 32 bars |
| D | Melody | vocal only vs vocal + gap-fill |
| E | Architecture | baselines, HMM, Phase 3 style note encoder-decoder (with/without temporal bias), beat-aligned Transformer, + CRF, iterative masked-chord Transformer |
| F | Pretraining | none vs Hooktheory |
| G | Genre | none / added / FiLM, with label dropout |
| H | Amount of data | 25 / 50 / 100% of training songs |

## Scoring
Exact chord, root, macro-F1, chord-change F1 (against a rate-matched random baseline), function accuracy, NLL. Song-level bootstrap intervals; repeat seeds for finalists. Also melody-shuffle and genre-swap checks.
The **test split is used once**, for the finalist chosen on validation.

## Test protocol (written before any test score was computed)
- Candidates: `J_all`, `J_ft`, `F_ft_masked`, 3 seeds each. The finalist has the highest mean validation accuracy.
- The test table contains only: majority, HMM, `A_old`, `base`, `E_masked`, the finalist (3 seeds each), and the finalist's 3-seed probability average.
- Main metric: 84-class beat accuracy on the fixed test beats. Paired song bootstrap for: `base` vs `A_old`, and finalist vs `E_masked`, `base` and HMM.
- Also reported for the finalist: melody-only key, shuffled melody, per-genre accuracy. Nothing is retuned afterwards.

## Results (25 Dec 2026)
Test accuracy, 84 classes, mean of 3 seeds, 1,281-song snapshot:

| Model | Test | Validation |
|---|---|---|
| Most common chord | 22.6% | 17.2% |
| HMM | 29.1% | 28.1% |
| Transformer, old data | 30.1% | 29.6% |
| Transformer, new data | 32.2% | 32.0% |
| + masked-chord training | 33.6% | 34.1% |
| **J_ft**: masked, trained on new + old + Hooktheory, then tuned on new | **35.1%** | 37.2% |

- J_ft beats the HMM by 3.7-8.4 points and `base` by 1.7-4.0 (95% intervals). New vs old data: -0.4 to +4.4, inconclusive.
- J_ft with a shuffled melody scores 20.4%; with a melody-only key 31.0% (seed 0, normal score 35.4%).
- Macro-F1 stays near 0.036: rare chords are still not learned.
- Round 2 configurations were chosen after seeing round 1 validation scores, so validation numbers are slightly optimistic.
- Artists in the old dataset are anonymous IDs, so overlap between old training songs and new test songs could not be checked.
- This test split has now been used. A later phase should take a fresh snapshot and score artists not used here.

## Files
`01_data_and_cleaning.ipynb`, `02_experiments.ipynb`, `03_final_test.ipynb`: executed notebooks. `p5a/`: code. `runs/`: metrics. `checkpoints/`: weights.
Rebuild data: `python -m p5a.build`. Train: `python -m p5a.experiments <name>`. Rewrite notebooks: `python make_notebooks.py 01 02 03`.
