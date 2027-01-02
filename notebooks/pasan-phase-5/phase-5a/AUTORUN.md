# Phase 5a autorun: read this first

Goal: as extraction adds songs, keep improving the prediction of Roman numerals (84 classes per beat) from the sung melody.
A run happens every 6 hours while the Claude session is open.

- **Notion log:** https://app.notion.com/p/4423ce5b6bf981c7a463c516c52fb168 (the only Notion page to write to)
- **Background:** `README.md` (Phase 5a, 25 Dec). Its test split is used up and its numbers are not comparable with those here.

## Limits
- Create, save and change files only in this folder. The extraction DB, audio, data and other folders are read-only.
- No commits, pushes or branch switches. Never stop or slow the extraction.
- About 1-2 notebook runs per run.

## Current state
| | |
|---|---|
| Latest finished run | R13 (files under `runs/auto/R13`, new data build; R12 under `runs/auto/R12`, R06 data). Earlier: R10 (R07 to R10 use the R06 data; R07 to R09 files are under `runs/auto/R06`, R10 under `runs/auto/R10`; no notebooks) |
| Three suggestions per song | `loopfit.three`: safe version + two fitted four-bar loops (R09); listening examples in `suggestions/` |
| Plan approved by Pasan | R10 done, target missed. Tempo-aware structured version done. R12 done on 1 Jan 2027, target missed. R13 done on 1 Jan 2027: neither more nor cleaner songs helped. **Listening test 3 built on 2 Jan 2027, waiting for 5 to 10 listeners.** R11 not approved yet |
| Schedule | The 6-hour recurring job was cancelled by Pasan on 28 Dec. Runs now happen only when asked |
| Best single model | `J_long` (R06: validation 37.08%, test 34.25%, mean of 3 seeds) |
| Best prediction | `J_long+BiLSTM` (R06): both seed averages averaged, 6 trained models, validation 38.38%, test 35.32% |
| Before that | `J_ft+BiLSTM` trained on R04 data (R05): validation 37.87%, test 34.61% |
| Best with a melody-only key | `J_key+BiLSTM_key` + learned key finder, two likeliest keys combined (R07): validation 35.19%, test 33.00% (before: 33.73 / 31.71%) |
| Best pipeline | `auto.build`: chord+melody key, loose cleaning for joint training, medium for tuning on new songs |

## Fixed split (never change)
`auto_split.json`, made on 27 Dec 2026 from 2,534 songs.
- **Test:** 340 songs whose artists and titles were not in the first 1,281-song snapshot. 214 are scored (68,511 beats).
- **Validation:** 349 songs, 209 scored (63,103 beats).
- Songs that share an artist or title with either set are kept out of training, including Hooktheory. New songs by other artists go to training.
- `auto_eval_hash.json` stores hashes of the labels and scored beats. `build` stops if they change.
- Decisions use validation only. Test is reported, never used to choose.
- Comparing many ideas on one validation set slowly makes it optimistic. Treat gains under about 0.5 points as noise unless the interval excludes zero.

## How to run
From this folder, with `P5A_DEV=cpu` so the GPU stays free for the extraction:
```
P=../../../.venv/bin/python; export P5A_DEV=cpu PYTHONDONTWRITEBYTECODE=1
$P -m p5a.auto build R02              # overwrites data/auto/store: never while a training is running
$P -m p5a.auto baselines R02
./auto_train.sh R02 3 J_ft NEWMODEL   # 3 seeds each (SEEDS="0" for one), resumable; run in the background
taskpolicy -b $P -m p5a.auto test R02 J_ft NEWMODEL    # also writes seed averages (NAME_avg) and all models together (A+B)
$P -c "from p5a.auto_report import notebook; notebook('R02', ['J_ft','NEWMODEL'], [('NEWMODEL','J_ft')], 'note')"
```
`diff(load('R02'), 'J_ft', load('R01'), 'J_ft', 'val')` in `p5a/auto_report.py` compares two runs.

- **Check first whether extraction is running** (`pgrep -fl "extraction/run.py"`). Pasan stopped it on 27 Dec, before 15:28, and asked for faster training. It was running again at 18:33, and he cancelled it again before 21:56 and asked for speed. It restarted at 23:29 on 27 Dec and was still running at 08:56 on 28 Dec. It was off around midday and restarted at 17:34 on 28 Dec.
  - **Extraction stopped:** `FAST=1 ./auto_train.sh RUN 4 NAME...` uses normal priority. With 4 trainings an epoch of the joint stage takes about 75 s, against about 330-350 s at background priority. 6 at once also works: about 80 s, or 100 s while scoring scripts run beside them.
  - **Extraction running:** use the default mode, described below. If it restarts during a fast run, stop those trainings and rerun without `FAST=1` (finished seeds are kept, unfinished ones start over).
  - `taskpolicy -B` did not speed up trainings that had been started at background priority; they had to be restarted.
- While extraction runs: at most 3 trainings at once, always with `taskpolicy -b`. With 3, extraction ran at 0.310 s per audio second (234 songs) against 0.315 before (261 songs). With 9 at normal priority it slowed to about 0.48.
- At background priority one model with 3 seeds takes roughly 1.5-2 hours when 3 trainings run together, so a run has room for about 2 models. In R06 it was slower: `J_ft` and `BiLSTM` (6 trainings) plus `J_long` (3, second stage only) took over 8 hours, longer than the 6 hours between runs.
- If a scheduled run starts while training is still going, finish that run first.

## Runs
### R01 (27 Dec 2026, 2,535 songs)
Accuracy, mean of 3 seeds:

| Model | Validation | Test |
|---|---|---|
| Most common chord | 18.6% | 22.3% |
| HMM | 28.5% | 27.8% |
| `J_ft_first`: 874 training songs from the first snapshot | 36.0% | 32.8% |
| `J_ft`: all 1,826 training songs | 36.5% | 32.9% |
| `J_ft_avg`: 3 seeds averaged | 37.1% | 33.2% |
| `FuncFirst`: function first, then the numeral | 35.9% | 33.2% |
| `FuncFirst_avg` | 36.3% | 33.5% |

- **More data:** `J_ft` minus `J_ft_first` is +0.46 points on validation (95% interval -0.09 to +1.02) and +0.08 on test (-0.39 to +0.53). Twice the songs gave no clear gain.
- **Seed averaging:** +0.63 on validation (0.42 to 0.84), +0.38 on test (0.20 to 0.56). Small but reliable, at 3 times the prediction cost.
- **Function first:** -0.63 on validation (-1.11 to -0.16), +0.36 on test (-0.03 to +0.77). Validation decides, so `J_ft` stays; do not switch because of the test column.
- With a melody-only key `J_ft` drops to about 29.6% on test; with a shuffled melody to about 19%.

### R02 (27 Dec 2026, 2,827 songs, 2,083 available for training)
| Model | Validation | Test |
|---|---|---|
| Most common chord | 18.6% | 22.3% |
| HMM | 28.5% | 28.2% |
| `J_ft` | 36.5% | 33.0% |
| `BiLSTM` | 36.2% | 33.5% |
| `J_ft_avg` | 37.1% | 33.4% |
| `BiLSTM_avg` | 36.8% | 33.8% |
| `J_ft+BiLSTM`: both seed averages averaged | **37.6%** | 34.1% |

- **More data:** `J_ft` R02 minus R01 is -0.03 on validation (-0.49 to +0.44) and +0.11 on test (-0.36 to +0.55). No gain from 257 more training songs.
- **BiLSTM:** no clear difference from `J_ft`: -0.27 on validation (-0.95 to +0.34), +0.51 on test (-0.19 to +1.23).
- **Both together:** +0.49 on validation (0.11 to 0.85) and +0.68 on test (0.24 to 1.14) over `J_ft_avg`. It uses 6 models instead of 3, so part of the gain may come from the count, not the mix. Not separated yet.
- **Chord timing at prediction time** (`python -m p5a.rhythm R02 J_ft`, on `J_ft_avg`, no training). Human 4/4 bars change chord on beat 1 in 76% of cases, beat 2 4%, beat 3 24%, beat 4 7%.
  - Best version (`free1@0.1`: a change is free on beat 1 and dearer elsewhere) gives +0.17 on validation (-0.00 to +0.34) and -0.01 on test (-0.16 to +0.14): exact accuracy does not really change.
  - Chord changes land better: change F1 goes from 52.0 to 55.3 on validation and 49.0 to 51.9 on test. No interval was computed for this. Predicted changes drop from 22% to 17% of beats (true: 26%).
  - The bar position adds nothing to exact accuracy over a flat penalty (-0.06 validation). Strong settings make chords stay too long and lose up to 6 points.
  - The first grid was too strong, so weaker settings and `free1` were added after seeing its results. Treat the small gain as optimistic.

### R03 (27 Dec 2026, 3,093 songs, 2,332 available for training)
Partial credit in training. Exact accuracy, function accuracy and the partial-credit score:

| Model | Val exact | Test exact | Val function | Test function | Val credit | Test credit |
|---|---|---|---|---|---|---|
| `J_ft` (3 seeds) | 36.7% | 33.0% | 54.1% | 53.0% | 46.5% | 43.7% |
| `J_soft10` (1 seed) | 36.5% | 32.7% | 54.5% | 53.4% | 46.6% | 43.9% |
| `J_soft25` (3 seeds) | 36.7% | 32.9% | 54.4% | 53.6% | 46.8% | 44.0% |
| `J_ft_avg` | 37.4% | 33.3% | 54.7% | 53.4% | 47.0% | 44.0% |
| `J_soft25_avg` | 37.2% | 33.4% | 54.9% | 54.1% | 47.2% | 44.5% |
| `J_ft+J_soft25` | 37.5% | 33.5% | 55.0% | 53.8% | 47.3% | 44.3% |

- **Partial credit does not raise exact accuracy:** `J_soft25` minus `J_ft` is +0.07 on validation (-0.24 to +0.39) and -0.09 on test (-0.42 to +0.23). The +0.5 lead at seed 0 was chance.
- **Its mistakes are slightly closer to the right chord:** credit +0.28 on validation (0.02 to 0.57) and +0.35 on test (0.08 to 0.63); this score uses the training rule, so it favours `J_soft`. Function +0.24 on validation (-0.12 to +0.62, unclear) and +0.55 on test (0.20 to 0.93).
- **More data:** `J_ft` R03 minus R02 is +0.19 on validation (-0.17 to +0.53) and -0.00 on test (-0.37 to +0.35). Second run in a row with no clear gain.
- **Model mix:** 6 Transformers (`J_ft+J_soft25`) gain only +0.15 on validation over `J_ft_avg` (-0.03 to +0.34), against +0.49 for the Transformer + BiLSTM mix in R02. The R02 mix is also ahead of them on test (0.61, 0.19 to 1.03) but equal on validation (0.09, -0.37 to +0.54), and it was trained on older data. So mixing different model types probably matters more than their number.
- `J_ft+BiLSTM` (R02) stays the best prediction.
- **Credit rule:** half the share of common notes (if 2 or more) + 0.25 same function + 0.25 same root; C against A minor is 0.5. The shared part of the target is spread by credit times the square root of chord frequency (frozen in `auto_chord_freq.json`).

### R04 (27 Dec 2026, 3,228 songs, 2,451 available for training)
| Model | Validation | Test |
|---|---|---|
| `J_ft` | 36.8% | 33.3% |
| `J_timew` | 36.7% | 33.4% |
| `J_bar` | 36.8% | 33.2% |
| each with 3 seeds averaged | 37.5% | 33.8% |

- **Chord timing in the labels changes nothing:** `J_timew` minus `J_ft` -0.05 on validation (-0.18 to +0.08), +0.13 on test (-0.02 to +0.28). `J_bar` minus `J_ft` +0.02 (-0.13 to +0.19), -0.08 (-0.23 to +0.07). `acc_firm` shows the same.
- **More data:** `J_ft` R04 minus R03 is +0.10 on validation (-0.28 to +0.47) and +0.36 on test (0.02 to 0.67).
- The R02 mix `J_ft+BiLSTM` stays the best.
- `test` can now run once per model at the same time (scores are written under a lock, about 80 s each); `mix RUN A B` then scores averages without predicting again.

### R05 (27 Dec 2026, same data as R04)
`J_var` = `J_ft` without the new songs that have under 4 chords or one chord on over half the labelled beats (388 of 1,548 and 760 of 2,359 left out). `python -m p5a.r05_report` prints all of this.

| Model | Validation | Test |
|---|---|---|
| `J_ft` | 36.8% | 33.3% |
| `J_var` | 36.4% | 32.5% |
| `BiLSTM` | 36.3% | 33.9% |
| `J_ft_avg` / `J_var_avg` / `BiLSTM_avg` | 37.5 / 37.0 / 36.7% | 33.8 / 33.0 / 34.2% |
| `J_ft+BiLSTM` | **37.9%** | 34.6% |
| `J_var+BiLSTM` | 37.7% | 34.3% |

- **The variety filter does not help:** `J_var` minus `J_ft` is -0.38 on validation (-0.90 to +0.09) and -0.84 on test (-1.31 to -0.37); seed averages -0.58 (-1.15 to -0.03) and -0.81 (-1.39 to -0.26). It is not separated whether the kind of songs or just having fewer new songs causes this; that needs a control with the same number of random songs removed.
- It does vary its chords a bit more: 5.1 chords per validation song against 4.7 (true 6.9), change F1 52.3 against 51.3. Songs where one chord takes over half the predicted beats: 53% against 55% on validation (true 20%), 49% against 58% on test (true 18%).
- **Best mix refreshed:** `J_ft+BiLSTM` minus the R02 mix is +0.26 on validation (-0.14 to +0.65) and +0.54 on test (0.24 to 0.86). Best so far, but the validation gain is not certain.

### R06 (28 Dec 2026, 3,431 songs, 2,637 available for training)
`J_long` starts from `J_ft`'s first stage (same seed) and is tuned on new songs with 256-beat windows instead of 64; same beats and steps per epoch, each beat predicted about twice as before. `python -m p5a.r06_report` prints the comparisons.

| Model | Validation | Test |
|---|---|---|
| `J_ft` | 36.5% | 33.4% |
| `BiLSTM` | 36.6% | 33.8% |
| `J_long` | 37.1% | 34.3% |
| `J_ft_avg` / `BiLSTM_avg` / `J_long_avg` | 37.1 / 37.0 / 37.7% | 33.8 / 34.4 / 34.9% |
| `J_ft+BiLSTM` | 37.9% | 34.6% |
| `J_long+BiLSTM` | **38.4%** | 35.3% |

- **Longer context helps the mix:** `J_long+BiLSTM` minus `J_ft+BiLSTM` is +0.52 on validation (0.07 to 0.98) and +0.76 on test (0.26 to 1.27). Against the R05 best: +0.52 (0.03 to 1.01) and +0.70 (0.16 to 1.29). Validation only just excludes zero, and many ideas have been compared on it.
- **Alone it is less certain:** `J_long` minus `J_ft` is +0.53 on validation (-0.28 to +1.36), +0.83 on test (0.09 to 1.58).
- **It does use the context:** the same weights read with 64 / 128 / 256 / 512 beats score 36.3 / 36.9 / 37.1 / 36.8% on validation. `J_ft` read with 256 beats without retraining loses about 1 point (checked on R04 models).
- **The cost: even less variety.** `J_long` predicts 3.8 chords per validation song (`J_ft` 4.9, true 6.9). One chord takes over half the beats in 71% of validation songs for the new mix, 62% for `J_ft+BiLSTM` (true 20%). Change F1 is 48.2 against 51.1. Function accuracy and top-3 (70.5%) hardly move.
- **More data:** no gain. R06 minus R04 on validation: `J_ft` -0.21 (-0.71 to +0.34), `BiLSTM` +0.22 (-0.26 to +0.72), their mix 0.00 (-0.45 to +0.45). `J_ft` since R01 (811 more training songs): +0.05 on validation (-0.57 to +0.69), +0.57 on test (0.09 to 1.07).
- **Making common chords less likely when predicting** (`python -m p5a.balance RUN MODEL...`): no accuracy gain; choosing the strength on half the validation songs and scoring the other half gives -0.02 to -0.05. Dividing by training frequency to the power 0.2 is a nearly free option for variety: on the new mix 4.3 chords per song instead of 4.0, one-chord songs 67% instead of 71%, accuracy unchanged on validation, -0.14 on test. Stronger settings cost accuracy. Off by default.

### R07 (28 Dec 2026, same data as R06; asked for by Pasan)
**1. Choosing chords as a sequence** (`p5a.sequence`, R06 mix, no training): worse, so no chord-by-chord model was trained.
- Validation, normal 38.38%: most confident beats first in 4 / 10 rounds 37.1 / 35.9%, bars first 36.8 / 35.3%, re-choosing 2-bar blocks 37.1 / 36.5%. One-chord songs rise from 71% to 78-89%: the models copy the chords around them.
- Chord-to-chord moves from Hooktheory: 38.35% at strength 0.2 (-0.18 to +0.13). More true moves are found (10.6 against 9.1%), but order above shuffled order does not improve. Only validation was run.

**2. Melody-only key** (accuracy with the key found from singing alone, validation / test):

| Models | Old key finder | Learned finder | Learned, 2 keys combined | Normal key |
|---|---|---|---|---|
| `J_long+BiLSTM` | 33.73 / 31.71% | 34.59 / 32.01% | 34.88 / 32.58% | **38.38** / 35.32% |
| `J_key+BiLSTM_key` | 34.01 / 32.39% | 34.68 / 32.64% | **35.19** / 33.00% | 38.14 / 35.37% |

- All changes together against the old finder and models: +1.46 on validation (0.51 to 2.52), +1.29 on test (0.49 to 2.12).
- **Key finder** (`p5a.keyfinder fit`, weights in `auto_keyfinder.npz`): a linear model on singing time per note overall, on beat 1, at phrase starts and ends, in long notes, and steps between notes. Right main key for 84.2 / 82.2% of songs, before 80.9 / 79.4%. "Right" means equal to the key from chords and melody, which is itself an estimate.
- **Combining the two likeliest keys** (`p5a.newkey`): with `J_long+BiLSTM` +1.15 on validation (0.35 to 2.05), +0.87 on test (0.19 to 1.57) over the old finder. Three keys are no better. `p5a.keymix` (model confidence as key evidence) gave nothing on held-out validation songs.
- **Training on melody-only keys** (`J_key`, `BiLSTM_key`: second stage only, half of the windows in the melody-only frame, best epoch chosen with that key; 28% of windows actually differ): with two keys combined +0.31 on validation (-0.16 to +0.81), +0.42 on test (0.02 to 0.80). With the normal key -0.24 on validation (-0.64 to +0.15). A small gain that is not certain; most of the improvement comes from the key finder.

### R08 (28 Dec 2026, same data as R06; asked for by Pasan)
Common chords count less in training: `J_cw25` / `J_cw50` = `J_long` with loss weight (1 / frequency of the true chord) to the power 0.25 / 0.5, 3 seeds each. `python -m p5a.variety_report val|test`. "One chord" = songs where one chord covers over half the predicted beats (true 20 / 18%).

| Averaged with `BiLSTM` | Val exact | Test exact | Val chords per song | Val one chord | Test one chord |
|---|---|---|---|---|---|
| `J_long` | 38.38% | 35.32% | 4.0 | 71% | 70% |
| `J_cw25` | 38.36% | 35.26% | 4.2 | 70% | 65% |
| `J_cw50` | 38.22% | 35.05% | 4.4 | 64% | 61% |
| `J_long`, frequency 0.2 when predicting | 38.39% | 35.18% | 4.3 | 67% | 63% |
| `J_long`, frequency 0.3 when predicting | 38.34% | 35.06% | 4.5 | 66% | 62% |

- **Not worth training:** the free adjustment when predicting gives about the same variety for the same accuracy. `J_cw50` alone loses 1.8 points on test (1.1 to 2.5).
- Melody fit stays 65-66% (validation). Chord order above shuffled order does not improve on validation.
- **Mistake fixed:** `fit(class_weight=...)` also weights the label smoothing, which pushes probability to very rare chords (loss 5.5 instead of 2.6). The six trainings were stopped after one epoch and restarted with weights per beat. Any older run that used `class_weight` together with label smoothing has this effect.

### R09 (28 Dec 2026, same data as R06; asked for by Pasan)
Three complete progressions per song, no training. `best of 3` lets the listener pick the closest one, so it is always higher than one answer; compare it only with other sets of three that share the same safe version.

| Safe version plus two alternatives | Val, one pick per song | Test | Val singing only | Test singing only |
|---|---|---|---|---|
| Safe version alone | 38.4% | 35.3% | 35.2% | 33.0% |
| **Two fitted loops** (`p5a.loopfit`) | **42.9%** | **39.1%** | **38.8%** | **35.7%** |
| Two famous loops (I V vi IV, vi IV I V) | 40.6% | 37.1% | 37.2% | 34.6% |
| Diverse paths (`p5a.suggest`) | 40.6% | 37.3% | 37.7% | 34.8% |

- **Fitted loops:** one chord per bar, four bars, repeated through the song; the model's log-probabilities are added over all repeats (frequency power 0.5, no Hooktheory move score, one loop per song; chosen from 18 settings on validation). The second loop needs 3+ different chords and must differ from the first in 2+ bars. Against famous loops: +1.0 to +3.5 on validation, +1.0 to +3.1 on test, -0.1 to +2.1 on test with singing only.
- Requiring 3+ chords costs 0.8 points on validation (0.3 to 1.4), nothing on test; kept for musical reasons.
- A loop alone scores 28.3 / 26.4% exact, well below the safe version. Loops fit the melody less (50%, real 53%, safe 65%), and the first has only 2.4 chords on average.
- Loops fitted to the song's own melody moved by some bars and two beats still reach 42.7% (val), so much of the gain comes from repeating the song's common chords, not from exact placement.
- Diverse paths beat the controls only when choosing every 4 or 8 bars, and often replaced one held chord by another.
- `python -m p5a.listen` writes `suggestions/`: 6 random test songs, 5 blinded versions each (`listening_test.html`, `answer_key.json`, `chord_sheets.md`). Song melodies are synthesised from the extracted singing. Nobody has listened to them yet.

### R10 (28 Dec 2026, R06 data): whole-song context — target missed
Pasan approved a plan of four runs (R10 to R13), one at a time. Baseline for all: the R06 mix `J_long+BiLSTM`, 38.38 / 35.32%.
- **`J_full`:** first stage on windows of up to 256 beats, second stage on whole songs, each read twice per epoch. Scored on whole songs.
- **`BiLSTM_long`:** first stage on windows of up to 256 beats, second stage like `J_long` (256 beats).
- **Source mix kept:** Hooktheory clips are short, so windows are grouped by length and drawn so that each source keeps its share of beats (54 / 30 / 15%, as with 64 beats). Class `Long` in `p5a/auto.py`.
- **Success, fixed before training:** `J_full+BiLSTM_long` beats 38.38% on validation with the interval above 0, and test is not worse. Also report songs where one chord takes over half the beats (R06 mix 71.3 / 69.6%, true 19.6 / 17.8%).
- **Checked before training:** old scores reproduce exactly after the code change; both models ran through every stage in miniature; `r10_report check` gives the R06 numbers.
- Trained 17:40 to about 03:05 at background priority. Score with `auto test`, then `python -m p5a.r10_report` (`runs/auto/R10/report.json`).

| Exact accuracy | Validation | Test |
|---|---|---|
| `J_long+BiLSTM` (R06, baseline) | 38.38% | 35.32% |
| **`J_full+BiLSTM_long`** (planned comparison) | 38.37% (-0.01; -0.57 to +0.55) | 35.03% (-0.29; -0.79 to +0.23) |
| `J_full`, 3 seeds averaged (mean of seeds 36.40 / 32.88) | 37.27% | 33.50% |
| `J_long`, 3 seeds averaged | 37.72% | 34.89% |
| `BiLSTM_long`, 3 seeds averaged (mean of seeds 36.67 / 34.54) | 37.69% | 35.12% |
| `BiLSTM`, 3 seeds averaged | 36.99% | 34.36% |
| `J_long+BiLSTM_long` | 38.32% | 35.50% |
| All four | 38.54% (+0.16; -0.10 to +0.41) | 35.35% |

- **Whole songs did not help the Transformer:** `J_full` - `J_long` is -0.45 (-1.29 to +0.32) / -1.39 (-2.16 to -0.64). It changed both stages, so which one is to blame was not separated.
- **256 beats helped the BiLSTM alone:** +0.70 (0.08 to 1.33) / +0.76 (0.05 to 1.50). The gain disappears in the mix.
- **Context beyond 256 beats adds almost nothing:** the same `J_full` weights read with 128 / 256 / whole song give 35.84 / 36.23 / 36.40 on validation and 32.41 / 32.85 / 32.88 on test.
- **Variety got slightly worse:** one chord on over half the beats in 74.6 / 73.4% of songs (R06 mix 71.3 / 69.6).
- **Function (summed):** 55.23 / 56.05%, no better than the R06 mix (55.51 / 56.43).
- Best stays the R06 mix. "All four" is not a new best: its gain is within noise and was one of several mixes looked at.
- **Before R11:** the 55.1% function baseline in the plan is from the R02 mix; the R06 mix already gives 55.5 / 56.4%, so compare with that or R10. `FuncFirst` (R01) already trained on function and gave no better function.

### Listening test 1 and the structured version (30 Dec 2026, R06 models, no training; asked for by Pasan)
**Pasan's ratings** (one listener; songs 1, 2, 4, 5, 6; "3/4" and "2/4" counted as out of 5): loop 1 4.4, famous loop 4.2, loop 2 4.0, safe 3.25 (4 songs), real 3.2. Song 9 (known to him, a training song, full length): real 5, safe 4, loops 3 to 3.5. Exact accuracy does not follow these ratings. His notes: repeated sections should get the same chords, chords should change every bar or half bar, less sitting on the tonic.

**Checked:** bars with nearly the same melody (cosine 0.9+) have the same true chord on 90 / 88% of beats (validation / test), a random bar of the song 32 / 28%.

**`p5a.structure`**: repeated bars share their probabilities and get the same chords, changes only on beats 1 and 3, optional limit on the share of one chord. Key from the singing alone. Settings from 108 on validation. Rule fixed before the final tuning: lose at most 0.5 points, no more changes on beat 3 than real songs, then fewest one-chord songs.

| Validation / test | Exact | One chord on over half | Changes per bar | Changes on beats 2 and 4 | Repeated bars, same chords |
|---|---|---|---|---|---|
| Safe | 35.19 / 33.00% | 69 / 68% | 0.75 / 0.75 | 17 / 18% | 83 / 81% |
| **Structured** (for listening) | 34.74 / 31.97% | 54 / 56% | 0.75 / 0.75 | 0 / 0% | 100 / 99% |
| Most exact setting (no limit on one chord) | 35.97 / 33.36% | 66 / 67% | 0.63 / 0.65 | 0 / 0% | 100 / 100% |
| Real | 100% | 20 / 19% | 1.04 / 1.05 | 10 / 12% | 90 / 88% |

- Structured minus safe: -1.38 to +0.47 / -1.82 to -0.29. Most exact minus safe: +0.17 to +1.43 / -0.06 to +0.77.
- **A first version was replaced after its test scores and test chord sheets had been seen:** it often swung between two chords inside every bar (same two chords as the bar before in 8.4% of validation bars, real 2.3%, now 2.4%). The fix was tuned on validation, but test is no longer a completely fresh check for this idea.
- Some songs still swing between two chords (song 5 of test 2).
- **Listening test 2:** `python -m p5a.listen2` writes `suggestions_2/`: 5 whole test songs, real / safe / loop 1 / structured, blinded, with rating buttons. Rated on 1 Jan 2027, see below.

### Listening test 2, tempo and melody quality (1 Jan 2027, no training; asked for by Pasan)
**Ratings** (one listener, whole songs, button scores). He asked to ignore songs 3 and 5 because their melodies are bad.

| Song | Structured | Real | Safe | Loop 1 |
|---|---|---|---|---|
| 1 | 4 | 3 (he wrote 3.5) | 4 | 2 |
| 2 | 4 | 4 | 2 | 1 |
| 4 | 3 (he wrote 3.5) | 3 | 3 | 2 |
| **Average 1, 2, 4** | **3.67** | 3.33 | 3.0 | 1.67 |
| Average of all five | 3.2 | 3.0 | 2.4 | 1.8 |

- Structured is never below safe or loop 1. Loop 1 won the short clips of test 1 but is last on whole songs: fixed loops are not worth building on. Three songs and one listener: a direction, not proof.

**Chord speed and tempo** (`python -m p5a.tempo_check`, `runs/auto/tempo_check.json`), 4/4 songs. Pasan's idea: fast songs change chords less often per beat.

| Tempo | Human: changes per bar | Human: beats kept with one chord per half bar / bar | Extracted: changes per bar |
|---|---|---|---|
| under 80 | 1.40 | 96 / 78% | 1.34 |
| 80-100 | 1.28 | 97 / 81% | 1.12 |
| 100-120 | 1.18 | 97 / 84% | 0.94 |
| 120-140 | 1.07 | 97 / 87% | 0.82 |
| over 140 | 0.93 | 98 / 91% | 0.77 |

- True on average in both sets (15,340 human sections, 2,821 songs), but tempo alone is a weak guide for one song: rank correlation with changes per bar -0.28 / -0.37.
- **The models do not know the tempo** (not an input) and do not follow it. Validation, slow to fast: real 1.29, 1.08, 0.93, 0.94, 0.79 changes per bar; safe 0.83, 0.68, 0.77, 0.73, 0.72. So they change too rarely mostly in slow songs.
- **Merging saved predictions:** one chord per half bar costs nothing (38.41 / 35.41% against 38.38 / 35.32% per beat), per bar -0.6 / -0.4, per two bars -4.2 / -2.9. Choosing the unit by tempo gives +0.06 / +0.10: nothing useful. Knowing the best unit for each song would give only +1.6 / +1.4.
- So the half bar is enough at every tempo, slow songs included. A model that works in half bars has not been trained yet.

**Melody quality by genre** (`python -m p5a.melody_check`, then `report`; all 7,297 extracted songs, 7,171 with 30+ sung notes). Six signs: the two pitch extractors disagree, jumps, zigzags, very short notes, notes outside the scale, off-pitch notes. Poor = worst fifth of all songs.

| Genre | Poor | Rap, rough or hardly sung (tags) |
|---|---|---|
| Metal | 60% | 71% |
| Hip-Hop | 41% | 42% |
| Blues | 23% | 28% |
| R&B & Soul | 23% | 17% |
| Dance & Electronic | 20% | 54% |
| Reggae | 17% | 27% |
| Christian & Gospel | 15% | 23% |
| Jazz | 15% | 31% |
| Latin | 15% | 15% |
| Rock | 14% | 16% |
| Country | 12% | 11% |
| Folk & Acoustic | 11% | 12% |
| Indie & Alternative | 7% | 12% |
| Pop | 5% | 11% |

- **Check against human melodies** (142 songs also in Hooktheory): rank correlation -0.41 (-0.54 to -0.28). Agreement with the human melody 77 / 70 / 57% from the best to the worst third. Good for genre averages, not for single songs: it did not flag song 3 of test 2 (rank 54 of 100) and ranks song 5 at 77.
- Blues and Hip-Hop are partly marked down for their style (notes outside the major scale), not only for extraction mistakes.
- **Melody quality does not explain accuracy** on the 423 validation and test songs with a score: rank correlation 0.00; exact 35.9, 37.5, 37.6, 36.1, 36.9% from the best to the worst fifth (only 17 songs in the worst, because the quality rules already remove most of them).
- Jazz melodies are fine, but 874 of 1,464 jazz songs were skipped for too little singing.

### Structured version that follows the tempo (1 Jan 2027, no training; step 1 of the plan)
`python -m p5a.tempo_structure tune|score`, singing only, settings in `auto_structure.json`. Changing chord costs `a + b * log2(tempo / 110)`; `a` below 0 encourages changes, `b` = 0 ignores the tempo. Rule fixed before tuning: at most 0.5 points below the structured version on validation, no more beat-3 changes and two-chord swings than real songs, then changes per bar closest to real in the five tempo groups.

| Validation / test | Exact | One chord on over half | Changes per bar | Under 80 BPM | Over 140 BPM | Average gap to real rate |
|---|---|---|---|---|---|---|
| Structured | 34.74 / 31.97% | 54 / 56% | 0.75 / 0.75 | 0.84 / 0.82 | 0.65 / 0.68 | 0.27 / 0.29 |
| **More changes, ignores tempo** (`more_changes_no_tempo`) | 34.67 / 31.84% | 47 / 45% | 0.96 / 0.96 | 1.07 / 1.03 | 0.86 / 0.92 | 0.09 / 0.19 |
| Follows tempo (`tempo_aware`) | 34.34 / 31.72% | 46 / 44% | 0.94 / 0.92 | 1.11 / 1.06 | 0.76 / 0.83 | 0.09 / 0.17 |
| Follows the tempo of another song | 34.30 / 31.79% | 46 / 45% | 0.94 / 0.93 | 1.06 / 1.00 | 0.84 / 0.91 | 0.09 / 0.19 |
| Real | 100% | 20 / 19% | 1.04 / 1.05 | 1.29 / 1.42 | 0.79 / 0.70 | 0 |

- **Encouraging changes helps, tempo does not add to it.** Ignoring the tempo, or using another song's, is about as close to real songs. `tempo_aware` passes the rule, but the simpler version does the same job, so **`more_changes_no_tempo` is the new version for listening**.
- Against structured: exact -0.59 to +0.50 / -0.63 to +0.36, so no clear loss. Slow songs still change too rarely.
- Four bars in a row with 3+ chords: 55% of places (structured 47%, real 76%). Two chords taking turns bar by bar: 15% (structured 8%, real 12.5%, loop 1 57%). Both on validation.
- Change F1 rises from 59.5 to 66.6 on validation, but part of that comes simply from changing more often on beat 1.
- **Not a completely fresh test:** the first grid let through only 7 of 128 settings and was widened. After the first test scores, the chord sheets showed E and Em taking turns (song 2 of test 2), so the bonus now counts only for a new root. Chosen settings and results hardly changed.
- Nobody has listened to it yet.

### R12: half-bar model (1 Jan 2027): target missed
Same songs as R06 (no new build), second stage only, from `J_ft`'s saved R06 first stage (linked in `checkpoints/auto/R12`), 3 seeds each. New layers start at zero, so every variant starts from the same model. Code: `p5a/halfbar.py`.
- `J_half`: all beats of a half bar share one prediction. In training a half bar's chord is given completely or not at all.
- `J_half_rep`: the same, and each bar also sees the average of the bars that repeat its melody (rule of `p5a.structure`, cosine 0.7, at least four bars apart). About a third of the beats have a repeat within the 256-beat window (16 validation songs).
- `J_half_tempo`: `J_half` plus the tempo (`store/bpm.json`).
- **Rule, fixed before training:** seed average at least +0.5 points on validation over `J_long` (37.72 / 34.89%), interval above 0, test not worse. `_rep` and `_tempo` are also compared with `J_half`.
- Controls: `J_long` merged to half bars without training (+0.05 / +0.06, so that alone is not a gain); `J_half_rep` with its repeats linked to wrong bars.
- Run: `FAST=1 ./auto_train.sh R12 6 J_half J_half_rep J_half_tempo`, then `python -m p5a.auto test R12 J_half J_half_rep J_half_tempo`, then `python -m p5a.r12_report`. Took about 45 minutes with extraction off.

| Seeds averaged | Validation | Minus `J_long` | Test | Minus `J_long` |
|---|---|---|---|---|
| `J_long` (R06) | 37.72% | | 34.89% | |
| `J_half` | 37.80% | +0.08 (-0.40 to +0.60) | 34.84% | -0.05 (-0.44 to +0.31) |
| `J_half_rep` | 38.43% | +0.71 (+0.02 to +1.46) | 34.76% | -0.13 (-0.69 to +0.45) |
| `J_half_tempo` | 38.32% | +0.60 (0.00 to +1.20) | 34.55% | -0.34 (-0.81 to +0.12) |
| `J_half_rep`, wrong repeats | 37.69% | -0.03 | 34.58% | -0.32 |
| `J_long+BiLSTM` (best) | 38.38% | | 35.32% | |
| `J_half_rep+BiLSTM` | 38.77% | +0.39 (0.00 to +0.75) over the best mix | 35.49% | +0.18 (-0.12 to +0.47) |

- **No model passes the rule.** `J_half_rep` meets the validation part, but its test score is 0.13 lower. `J_long+BiLSTM` stays the best.
- **The validation gain is fragile.** Single seeds average 37.21% against 37.08% for `J_long` (+0.13), and 33.89 against 34.25% on test. Most of the +0.71 appears only when the seeds are averaged. Three models were compared, which also makes a lucky result likelier.
- **Repeats are used a little:** linked to wrong bars the same models lose 0.74 on validation and 0.18 on test (no interval computed).
- **Half bars alone** change nothing in accuracy, but chord changes are placed better (change F1 49.3 to 54.5 on validation, 46.1 to 50.4 on test). Merging `J_long` without training already gives 53.1 / 49.2.
- **Tempo:** no gain on test, and the models still do not change more often in slow songs (0.76 per bar under 80 BPM, real 1.29).
- **One chord over half the song** hardly moves (72% to 70% on validation, real 20%).
- **Lead, not a result:** with the key from the melody alone (old finder), `J_half_rep+BiLSTM` beats `J_long+BiLSTM` by +0.53 (0.13 to 0.91) on validation and +0.45 (0.16 to 0.75) on test. This was not the rule and is one of many comparisons. It is not the best singing-only setup (35.19 / 33.00%); testing it properly needs `J_half_rep` trained like `J_key`.

### R13: more songs or cleaner songs? (1 Jan 2027: neither helped)
New build with all 7,297 extracted songs: 6,311 for training (R06: 2,637). Validation and test inputs, labels and scored beats are identical to R06. The R06 data is kept in `data/auto/store_R06` and `songs_R06.pkl`; older models that need `key_shift.npy` or `bpm.json` must use it or make those files again. Code: `p5a/r13.py`.

Same model for all three, 3 seeds each: `J_ft`'s first stage, then `J_long`'s second stage. Epochs are as long as in R06 (20,000 and 7,734 windows), so only the songs differ, not the amount of training.

| Version | New songs, stage 1 | New songs, stage 2 | Windows, stage 2 |
|---|---|---|---|
| `J_all` | 6,213 | 4,104 | 76,504 |
| `J_clean`: without the worst fifth by melody | 4,974 | 3,283 | 61,227 |
| `J_random`: without as many random songs, another draw per seed | 4,974 | 3,283 | about 61,250 |

- The worst fifth is taken among the songs used in each stage. The quality rules already drop most poor melodies: only 9% of the stage 2 songs belong to the worst fifth of all songs.
- **Rules, fixed before training** (validation, three seeds averaged): at least +0.3 points and the interval above 0. More songs: `J_all` against R06 `J_long`. Cleaner songs: `J_clean` against `J_random`. To become the new best model, test must not be worse either.
- Limit: equal training length could hide a gain that needs longer training.
- Run: `FAST=1 ./auto_train.sh R13 6 J_all J_clean J_random`, then `python -m p5a.auto test R13 NAME` for each, then `python -m p5a.r13 report`.

Results (three seeds averaged; intervals are 95%, over songs):

| Model | Validation | Test | Validation, with `BiLSTM` | Test, with `BiLSTM` |
|---|---|---|---|---|
| `J_long` (R06, 1,667 songs in stage 2) | 37.72 | 34.89 | 38.38 | 35.32 |
| `J_all` | 37.53 | 34.49 | 38.45 | 35.31 |
| `J_clean` | 37.82 | 34.56 | 38.47 | 35.46 |
| `J_random` | 37.60 | 35.15 | 38.31 | 35.52 |

| Question | Validation | Test | Rule met |
|---|---|---|---|
| More songs: `J_all` minus R06 `J_long` | -0.19 (-0.82 to 0.36) | -0.40 (-1.00 to 0.16) | No |
| Cleaner songs: `J_clean` minus `J_random` | +0.22 (-0.32 to 0.76) | -0.59 (-1.25 to 0.04) | No |

- **Best model unchanged:** R06 `J_long+BiLSTM`, 38.38 / 35.32. The mixes above differ from it by at most 0.09 on validation, with every interval across 0.
- **Single seeds, validation:** `J_long` 37.29, 37.06, 36.87; `J_all` 36.77, 37.35, 36.67; `J_clean` 36.56, 37.30, 36.72; `J_random` 36.83, 36.73, 37.05. The seeds differ more than the versions do.
- **Genres:** songs in Pop, Indie, Folk, Country, Rock, Latin and Christian score higher with every version (about 39 against 35 on validation, 38.5 against 30 on test). `J_clean` against `J_random` in those genres: 39.42 against 39.00 on validation, 38.52 against 38.53 on test. R13 did not train on those genres alone.
- **Limit still open:** the first stage was best at epoch 11 to 14 of at most 14 in all nine trainings (12 to 14 in R06), so it may have stopped early. This run cannot say whether more songs help with longer training.
- The accuracies and both differences were recomputed with separate code and match.

### Listening test 3: does the version with more chord changes sound better? (built 2 Jan 2027, waiting for ratings)
Code: `p5a/listen3.py`. Everything is in `suggestions_3/`.
1. **Melody check (Pasan):** `melody_check.html`, 20 melodies without chords or titles. He marks each one good, bad or known, in order, and can stop at 8 good ones.
2. **Build:** `python -m p5a.listen3 build 1 3 4 ...` with the numbers marked good uses the first 8 and writes `listening_test_3.html` (one file with the sound inside, about 31 MB), `answer_key.json` and `chord_sheets.md`.
3. **Score:** save each listener's copied text in a file, then `python -m p5a.listen3 score FILE ...`.

- **Candidates:** 20 drawn at random from 40 test songs: not used in tests 1 or 2, 4/4, 2 to 4.5 minutes, no rap / rough / hardly sung tag, melody rated better than the average extracted song, one per artist. How well a version did on a song was not looked at when choosing.
- **Versions:** real, safe, new (`more_changes_no_tempo`, settings unchanged). Songs and versions come in another order for every listener. The page records how long each version was played and whether the listener knows the song.
- **Rule, fixed before anyone listened:** new beats safe if the average difference is above 0 with its whole 95% interval (listeners and songs both redrawn), with at least 5 listeners other than Pasan. A song counts for a listener only if all three versions are rated and each was played for 20 s or more. Real against new is reported too. Pasan's ratings are shown apart, because he knows the method and chose the melodies.
- **Limits:** only songs with clean melodies, so it says nothing about poor ones. The real chords come from the extraction, not from people.
- Checked with a trial build, since deleted: the new version reproduces its logged test scores (31.84% exact, 0.96 changes per bar), the page was tried in the browser, and the scoring was tried on simulated listeners with and without a real difference.

- **Built 2 Jan:** Pasan marked 19 of the 20 melodies good, 16 bad and none known. The test uses candidates 1 to 8, following the rule above. Do not build again once it has been sent: the ratings belong to this `answer_key.json`.
- **Changes per bar on these 8 songs (average):** real 1.36, safe 0.92, new 0.98. New changes more than safe in 4 songs and less in 4, and has the same chord as safe on 73% of beats (52 to 87% per song). So here the test compares two mostly similar versions that differ in which chords and where, not clearly in how often they change, and a small difference may not show. Songs were not swapped for this, because that would mean choosing them by what the versions did.
- **Checked on the final file:** all 32 players load, the 4 sounds of a song are equally long, and the chords heard in each of the 24 versions match the answer key.

## Next plan
**Proposed order (1 Jan 2027), waiting for Pasan's yes. Report after each.**
1. **(Done 1 Jan: more changes helps, tempo adds nothing)** **Tempo-aware structured version, no training.** Cost of changing chord depends on tempo, set on validation so that changes per bar follow real songs in each tempo group. Keep it if changes per bar are closer to real in the slow groups and exact accuracy falls by at most 0.5 on validation.
2. **(Done 1 Jan: target missed)** **R12, widened: half-bar model that knows tempo and repeats.** From `J_long`, scored per beat as before: (a) one prediction per half bar, (b) the same plus where the melody repeats. Tempo as an input only as a cheap extra (c), since following it added nothing in step 1. Success: at least +0.5 on validation over `J_long` with the interval above 0 and test not worse. Also report one-chord songs and changes per bar by tempo.
3. **(Done 1 Jan: neither helped)** **R13, widened: does more or cleaner data help?** Same model on (a) all songs extracted now, (b) without the worst fifth by melody, (c) without the same number of random songs. (b) against (c) answers the genre question, (a) against R06 answers whether to keep extracting. Success: +0.3 with the interval above 0. Earlier R13 ideas (old Jamendo, chords that fit the melody poorly) come after.
4. **(Built 2 Jan, waiting for listeners)** **Listening test 3:** real, safe, `more_changes_no_tempo` (R12 has no winner); 8 whole unfamiliar songs whose melody Pasan accepts by ear first; 5 to 10 listeners.
5. R11 (function output) after these.
- **Extraction:** R13 used 2.5 times as many songs in stage 2 and scored no better, so leave it paused. If it restarts, for example for genre conditioning, limit it to Pop, Indie, Folk, Country, Rock, Latin and Christian. Keep the finished songs of every genre: genre conditioning needs them. `run.py` has no genre option yet and its folder is read-only for these runs, so ask Pasan before adding one.

Earlier notes:
- Best when the normal key is available: `J_long+BiLSTM`. Best for singing alone: `J_key+BiLSTM_key` with the learned key finder.
- For more variety, use `balance.adjust(q, 'freq', 0.3)` on the probabilities; training for it (R08) was no better.
- Next ideas: run the listening test in `suggestions/`; train a model on loops or whole-song repeats, since pooling repeats helped; longer windows are now settled (R10: no gain in the mix); improve the key finder further (it is wrong for 16% of validation songs, and about 3 points separate the melody-only and normal key).
- `J_long` and `J_key` need only `J_ft`'s first stage. More songs have not helped in six runs (R13 included), so rebuild only now and then.
- Chord timing in the labels is settled (R04: no change). Next after R05: whole-song context or melody-only keys. Dropping old Jamendo is still untested.
- **Function model, now planned for R07 (Pasan's idea, 27 Dec; see "Function-level model" below):** train a function-only model (`FuncOnly`) with whole-song context if feasible, and refresh `BiLSTM`. It has to beat the function obtained by summing the numeral mix's probabilities, on validation.
- **One chord dominates too many predictions** (55% of validation songs, really 20%), and filtering songs hardly changed that. Dividing by chord frequency when predicting was tested in R06 (no accuracy gain); class weights as in Sun et al. 2020 are still open.
- (Done in R05 for the R04 songs) Retrain `BiLSTM` too when extraction is stopped, so `J_ft+BiLSTM` is refreshed on the newest data. Run `p5a.rhythm` on that mix (it takes only one model name now).
- Extra songs and softer targets have stopped helping exact accuracy. Next likely gains: cleaner labels, whole-song context (repeated sections), melody-only keys, distilling the mix into one model.

## Pasan's ideas (27 Dec 2026): do these first
He asked for two things, plus our own research into what else music theory offers:
1. **Chord timing in the labels.** Chords usually change once a bar or every half bar. Don't just take the longest chord in each beat; look at the whole bar. If a chord fills most of a bar, the bar is probably that chord, and an odd change late in the bar is probably an extraction mistake.
2. **Partial credit in training.** If the label is C and the model says A minor, both are tonic, so the loss should treat it as partly right, not fully wrong. This belongs in training, not only in evaluation.

### What was checked on 27 Dec (before R03)
Share of bars in 4/4 (0011 means the chord changes on beat 3):

| | 0000 | 0011 | 0001 | 0111 |
|---|---|---|---|---|
| Human (Hooktheory) | 71.9% | 19.0% | 3.3% | 0.9% |
| New songs | 69.9% | 17.4% | 3.8% | 3.5% |
| Old Jamendo | 74.8% | 9.1% | 6.1% | 8.5% |

`python -m p5a.bar_check` applies rules to our labels and compares them with human chords: 157 aligned sections, 91 songs. Exact agreement without rules is 82.8%.

| Rule | Change in agreement (95% interval) |
|---|---|
| Change on beat 2 moved to beat 1 | -0.8 (-1.3 to -0.4) |
| Change on beat 4 removed | -0.5 (-0.9 to -0.1) |
| Bar gets its chord if that fills 3+ beats | -1.4 (-2.1 to -0.8) |
| Every bar gets its longest chord | -13.9 (-16.5 to -11.6) |

- So **don't relabel bars with hard rules**. Changes on beat 3 are normal (19% of human bars).
- Wrong bar lines don't explain it: ours match the human ones in 122 of 128 sections.
- Limits: placement was fitted on the unruled labels, which favours them slightly. These are well-known songs, so rarer songs may have more mistakes. Sections of one song are not independent.
- The old Jamendo labels look worst: only 45% of their changes are on beat 1, against 67% for human labels and 63% for the new songs.

### Plan
- **Done in R03, partial credit (results above):** `J_soft` = `J_ft` with soft targets instead of uniform label smoothing. The true chord keeps most of the probability; the rest is shared by similarity: chord tones in common, same function (I/vi/iii tonic, IV/ii predominant, V/vii dominant), same root. Fix the similarity table before training and pick its strength on validation (start with 10% and 25% to other chords, one seed each).
  - Report exact accuracy (still decides), function accuracy, and a partial-credit score using the same table. The partial-credit score favours this model by design, so it can't be the reason to choose it.
- **Done in R02, chord timing without retraining (results above):** decode predictions with a harmonic rhythm prior: changing chord is cheap on beat 1, dearer on beat 3, dearest on beats 2 and 4. Learn the costs from Hooktheory; test on the saved models, validation first. An earlier CRF (`E_crf`) is the comparison to look at.
- **R04, chord timing in the labels:** give odd short changes less weight in training, or soft targets split between the two chords, instead of overwriting them. Also train once with the "3+ beats" rule on training labels only, since Pasan asked for it. Try dropping or down-weighting old Jamendo.
- Never change validation or test labels: `auto_eval_hash.json` guards them. If cleaned labels are also scored, report them as an extra column.
- **Later:** separate outputs for root, chord family and function; common progressions and cadences at phrase ends.

### Function-level model (assessed 27 Dec, before R04 finished)
Pasan asked for a model that predicts tonic / predominant / dominant instead of Roman numerals. Numbers from `python -m p5a.function_check` and `p5a.function_flow` (saved models, no training), validation / test:
- **Phase 3** (`experiments/pasan/notebooks/03_phase3_transformer_development.ipynb`, other data and split): function-only Transformer 57.7% (unweighted), against 49.8% for always tonic. Weighted, transition-loss and half-bar versions were no better on accuracy (56.5%, 56.5%, 55.6%).
- **Now, without a special model:** summing the R02 mix's numeral probabilities per function gives 55.1 / 56.1% (always tonic 48.8 / 50.6%), and 1.3 / 2.2 points more than taking the function of the predicted numeral. So always sum when reporting function.
- **R01 `FuncFirst` function head** equals summed `J_ft`: -0.06 (-0.63 to +0.46) / +0.44 (-0.01 to +0.93). Training on function gave no better function.
- **Choosing the function first** and then a numeral inside it costs 1.0 point on validation (0.5 to 1.6) and changes nothing on test.
- **If the true function were given,** numerals would reach 65 / 60%. So function is where the information is missing: about 83% of tonic beats are found, but only 26-28% of predominant and 32-34% of dominant ones.
- **Theory map** (adds III, III7 and G#dim as dominants of the relative minor, iii as tonic; other chords stay "other"): 51.4 / 50.1% against 44.3 / 44.6% for always tonic. Harder than the scale-degree map, so do not compare across maps.
- **Function progressions** learned from Hooktheory (T goes to PD, PD to T or D, D to T) add nothing when decoding: +0.01 (-0.23 to +0.26) on validation at the best strength. The control with no preferred direction does the same.
- **Judgement:** useful as a simpler output (function plus suggested chords), unlikely to raise numeral accuracy by itself. Only new information (whole song, phrase ends, repeated sections) could change that.

### Chord-variety filter (Pasan's question, 27 Dec; tested in R05: does not help)
- His Phase 3 rules: songs need 4+ chord roots that each last 2+ s and 1%+ of the chord time; windows need 2+ such roots and 2+ root changes. A later filter dropped windows whose longest chord lasts 6+ bars, or 4+ bars and twice the median of the others (1,754 of 6,282 training windows).
- Now: the extraction has no variety rule, `medium` needs 2+ chords per window, `loose` needs none, and nothing limits one dominant chord. Old Jamendo uses the 6,282 windows from before the later filter.
- `python -m p5a.variety_check` counts what such rules would cut (`runs/auto/variety_check.json`).
- Candidate test: apply it to training songs only, or down-weight those songs. Never filter validation or test.

### Is about 37% low? (Pasan's question, 27 Dec)
Checked with `p5a.paper_check val|hook` and `p5a.yeh_check` (R04 `J_ft`, seeds averaged, no training).
- **Published exact accuracy, melody only:** [Yeh et al. 2020](https://arxiv.org/abs/2001.02360), Hooktheory, 48 triads, one per half bar, true key given: HMM 31%, BiLSTM 35%, MTHarmonizer 38%. [Zeng and Lau 2021](https://www.mdpi.com/2079-9292/10/20/2469), Hooktheory, 84 chords: 28% LSTM, 29% BiLSTM+BGS, 37.4% theirs, with the true chord boundaries given. [Lim et al. 2017](https://arxiv.org/abs/1712.01011) is higher, but uses 24 chords, one per bar, major-key lead sheets only, over 60% of them C, F or G.
- **Ours, scored close to Yeh:** 40.0% on held-out Hooktheory sections (48 triads per half bar; most common chord 20.4%). Other split and minor-key handling, so "same level", not "better".
- **Ours, 84 chords per beat on Hooktheory:** 37.6% with human melody, chords and key, against 37.5% on our validation songs. So extraction noise is not the main limit.
- **The right chord is in our top 3 for 70% of beats** and in the top 5 for 85% (validation).
- **Teacher forcing:** if the true earlier chords are given, the same model scores 84% on validation, and simply repeating the previous true chord scores 74%. At chord changes it is 45%. Never compare such scores with melody-only ones.
- Merging to 24 major/minor chords adds only 2 points, one chord per bar adds nothing: chord detail is not the problem, the root is.
- **Report from now on:** top-3 accuracy next to exact accuracy.

### Do wrong chords still make musical sense? (Pasan's question, 28 Dec)
`python -m p5a.theory_check val|test` and `p5a.theory_check_order` on the R06 best mix, no training. Validation / test. `moved` = the mix's own predictions rotated within the song (right chords, wrong place).
- **Melody fit, clearly learned:** 65 / 67% of sung time falls on notes of the predicted chord; `moved` 47 / 47%, true chords 53 / 54%. 83 / 84% of the mistakes fit the melody at least as well as the true chord (`moved` 63 / 62%). The model follows the melody more closely than real songs do.
- **Close substitutes, weak:** 15.0 / 17.7% of mistakes share 2+ notes and the function with the true chord; `moved` 12.7 / 14.7%. Exact, same root or close substitute: 50.0 / 50.4%, but always I already gets 45.4 / 46.3%.
- **Timing is not the main problem:** letting predictions stretch by 1 beat (order kept) gives 43.8 / 40.6%, a gain of 5.4 / 5.3 points, but `moved` gains 7.0 / 6.4. No constant lag: moving everything 1 beat either way loses about 3 points.
- **Order, hardly learned:** sequence match (LCS F1) 49.3 / 47.0% against 48.8 / 46.5% for the same chords in random order (difference 0.1 to 0.8 / 0.2 to 0.8). The first control in `theory_check` ("same chords shuffled") allowed repeated neighbours and looked 4 points worse; ignore it, use `theory_check_order`.
- **True chord moves (such as IV to V) found within 1 beat:** 9.1 / 7.7% (`moved` 3.4 / 2.8%).
- **Dominant followed by tonic:** 70 / 67% (true 63 / 68%), so general cadence habits are there, but `othersong` has them too.
- **Suggests:** add progression knowledge that the melody alone does not give.

### Papers
- "Style VT" was not found under that name. It may be STHarm/VTHarm (Rhyu et al., "Translating Melody to Chord"), which `system.md` cites. That paper has not been read, so whether it gives partial credit is unknown. Ask Pasan if he has a link.
- [From Discord to Harmony](https://arxiv.org/abs/2509.01588) (2025, chords from audio): soft targets weighted by how consonant the notes are. Gains were small, about 0.5 points for basic chords and 1.5 for sevenths, with no seeds or intervals reported. Its formula moves a lot of probability: by our calculation a setting of 0.1 leaves only about 59% on the true class.
- [Yeh et al.](https://arxiv.org/abs/2001.02360): a BiLSTM trained on chord and function together (function loss weight 1.5). Similar to our `FuncFirst`; it teaches function but gives no partial credit between chords.
