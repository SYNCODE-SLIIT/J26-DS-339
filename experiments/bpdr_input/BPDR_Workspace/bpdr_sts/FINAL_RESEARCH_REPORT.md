# Adaptive Vocal Gateway & BPDR-STS v3 — Final Research Report

**Project:** `J26-DS-339` — *Genre-Aware Automatic Vocal Melody Harmonization Using Hierarchical Deep Learning*  
**Component 1:** *Universal Any-Background Pre-Conditioning, Adaptive Vocal Input Validation, Global Pitch-Drift Repair, and Natural Tessitura-Adaptive Speech-to-Singing (`BPDR-STS v3`)*  
**Researcher:** Liyanage L. N. P. (`IT23141506`)  
**Supervisors:** Prof. Dilshan De Silva & Prof. Samantha Thelijjagoda  
**Institution:** Sri Lanka Institute of Information Technology (SLIIT)  
**Date:** December 13, 2026 (claims corrected December 22, 2026)  

---

## 0. Corrected Goal & Findings (22 December 2026) — read this first

This version corrects claims in the 13 December report. The measured numbers in the tables are unchanged; what they are said to prove has changed. The original is kept in `archive_2026-12-13/`.

**Wider goal (22 December, later the same day):** Component 1 turns *any* voice into input the melody and chord parts can use. The goal below is one case of it. See `../documentation/Component1_Design_2026-12-22.md`.

**First result for the wider goal:** on 15 held-out public singers, giving the chord models the right key instead of a guess raised chord agreement by +14.8 points [+2.6, +31.0] (best case). Asking the singer when unsure was not shown to help: -1.2 [-4.2, +2.3], simulated answers. The main app now captures the key and beat and runs the team's chord models. Details and limits: design document, section 10.

**Corrected goal for this experiment:** help an **untrained person who is trying to sing** (off-key, unsteady, often half-read) sound better in their own voice, so the result can be harmonised. Keep their own tune where there is one, and move off-key notes to the *likely* intended notes. Plain speech is a secondary case, where the system makes a *plausible* melody; it does **not** predict a real song.

Sections 2–10 test **read speech** and therefore do not test this main case. Section 11 is the first work aimed at it.

**What is supported**
- The full pipeline runs, and its output has steadier, longer, more in-scale notes than raw speech. Much of this is by design: the system imposes steady in-scale notes, and plateau, scale adherence and harmonizability then measure them.
- Chord-tone fit is higher than for raw speech (`0.2746 → 0.4500`) on the 12 test clips. The rule-based heuristic also gains (`0.4224`), and BPDR is not significantly better than it (`p = 0.79`).

**What is not supported**
1. **No BPDR advantage was found.** BPDR and the parameter-matched entangled model do not differ significantly on any of 9 test metrics (Section 4). With 12 clips this is "no difference detected", not proof that they are equal.
2. **The pitch network has not been shown to learn real melodies.** On validation, all 9 saved models have pitch MAE `2.66–2.83 st`; always predicting the singer's median gives `2.60 st` and half the spoken contour gives `2.40 st`. (MAE favours flat guesses, and the training loss deliberately adds melodic spread, so point 4 is the stronger evidence.)
3. **The training targets are mostly misaligned.** The DTW aligner ignores the corpus's phoneme labels and includes pitch similarity in its cost. On 16 train/validation songs only about `21%` of targets overlap the correct sung vowel; the per-song median time error averages about `2.0 s` and the pitch-target error about `2.7 st`.
4. **Better labels alone are unlikely to fix this.** With phoneme-correct targets (32 songs, held-out singer and songs), spoken and sung pitch correlate at only about `0.06`. Simple models reach `2.68–2.69 st` against `2.72 st` for the constant guess, and duration improves only from `0.628` to `0.607–0.612` (log-ratio MAE). This applies to these features and this corpus.
5. **The test is not clean.** Splits are singer-disjoint but not song-disjoint: `10/12` test and `6/8` validation recordings use songs also in training. The same 12 clips were used in six rounds (Phases 4, 4 v2, 4 v2.1, 5, 6, 7), so Phases 5–7 are **exploratory**. Confidence intervals resample clips, not the 3 singers, so they are likely too narrow.
6. **Four training songs were lost.** Singer KENN was skipped because the read files are 48 kHz and the sung files 44.1 kHz.

Scripts and logs: `results/review_2026-12-22/`.

---

## 1. Scientific Motivation & 3-Mode Adaptive Vocal Gateway
1. **Honest Phase 1 Negative Result (`Candidate R2`, ±25 c Blind Micro-Repair):** On already-sung recordings (Vocadito, VocalSet), reference-free blind micro-pitch repair is information-limited (`AUROC 0.62–0.64`) because natural expressive singing fluctuates by `19–25 c`.
2. **Unified 3-Mode Adaptive Vocal Gateway (`bpdr_sts/src/bpdr_sts/gate.py`, `drift_repair.py`, `pipeline.py`):** Rather than forcing one heuristic onto every voice, Component 1 computes a unified **Harmonizability Score (0–100%)**, estimates **global pitch drift** (Theil-Sen robust slope over 2 s sliding pitch-class windows) and **polyphony/backing-bleed risk**, and routes every input into one of 4 deterministic paths:
   - **REJECT (`RERECORD_REQUIRED`)**: Silence, severe clipping (`>= 2%`), or insufficient voicing (`< 10%`).
   - **Mode 1 (`ACCEPT_UNCHANGED`)**: Clean singing (`plateau >= 0.209`, `|drift| < 65 c`) passes through bit-for-bit untouched (**`0.0` sample max-abs diff**).
   - **Mode 2 (`ACCEPT_DRIFT_CORRECTED`)**: Amateur singing with gradual tonal-center drift (`plateau >= 0.209`, `|drift| >= 65 c`) is un-warped smoothly via continuous Praat TD-PSOLA PitchTier correction (`unwarp_global_pitch_drift`) with automatic rollback if `|drift_after| >= 0.85 * |drift_before|`.
   - **Mode 3 (`ACCEPT_MUSICALIZED`)**: Spoken lyrics or speak-singing (`plateau < 0.209`) are transformed into a harmonizable singing waveform via **Genre-Aware BPDR-STS v2.1** (`Pop`, `Jazz`, `Lo-fi`, `Gospel` profiles) with inter-phrase breath attenuation (`-14 dB` pre-reverb) and wide-leap pitch clamping/55 ms legato smoothing.

---

## 2. Dataset & Provenance Summary
- **Paired Speech–Singing Corpus (`NUS-48E`, `48` songs, `12` singers):** Strictly singer-disjoint split (`seed=339`, `results/phase1/paired_corpora_manifest.json`):
  - **Train:** `28` songs (`7` singers: `JLEE, KENN, MCUR, MPOL, MPUR, PMAR, SAMF`; `24` used; KENN skipped, see Section 0)
  - **Validation:** `8` songs (`2` singers: `ADIZ, NJAT`)
  - **Test:** `12` recordings (`3` singers not in training: `JTAN, VKOW, ZHIY`; `10` of the `12` use songs that are in training)
- **Other Corpora (the gate threshold was calibrated on Vocadito, so Vocadito is not zero-shot):** `40` Vocadito solo singing tracks (`29` singers), `12` HumTrans amateur humming tracks, and studio spoken passages (`speech.wav`, `speech_noise.wav`).

---

## 3. Phase 2c 3-Seed Architecture Comparison (`NUS-48E` Validation, `n = 8`)
Pre-registered declaration: `declarations/phase2c_multiseed_declaration.json` (`SHA-256: f2bf15e7a76e077be06b0e9565d54feb1e284e73fe03f2f1aea4f19bbb3b62b0`).  
Parameter-matched within `2.94%` (`<= 15%` parity rule): `EntangledSTSModel` (`63,961`), `BPDRSTSModel` (`62,081`), `BPDRCNNBiGRUModel` (`63,913`). Seeds `[339, 340, 341]`, `50` epochs each (`results/phase2c/phase2c_multiseed_results.json`):

| Architecture | Params | Val Loss ↓ | Dur MAE ↓ | Pitch MAE (st) ↓ | Interval Std (st) | Contour Spearman ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **entangled** | `63,961` | `1.6361 ± 0.0032` | `0.6241 ± 0.0157` | **`2.7717 ± 0.0243`** | `3.6091 ± 0.0943` | `0.8034 ± 0.0225` |
| **bpdr_bigru (lowest val loss)** | `62,081` | **`1.6263 ± 0.0101`** | **`0.6125 ± 0.0080`** | `2.8757 ± 0.0592` | `3.6725 ± 0.0279` | `0.8040 ± 0.0080` |
| **bpdr_cnn_bigru** | `63,913` | `1.6652 ± 0.0211` | `0.6143 ± 0.0078` | `2.8828 ± 0.0063` | **`3.7707 ± 0.1296`** | **`0.8300 ± 0.0097`** |

`bpdr_bigru` (seed `341`, `val_loss=1.6122`) was selected as `bpdr_best_v2_1.pt` by the declared rule (lowest mean validation loss among BPDR models). The gap to `entangled` is small (`1.6263` vs `1.6361`), and `entangled` has the lower pitch MAE. All errors here are scored against the misaligned targets described in Section 0 (`SHA-256: 875e4dcda78b0854634a1074d1264b59b985f749f694d7ff8ee8ff7c508da53c`).

---

## 4. Phase 4 v2.1 Test on `NUS-48E` (`n = 12`, `3` Held-Out Singers, Third Use of This Test Set)
Pre-registered declaration: `declarations/phase4_v2_1_confirmatory_declaration.json` (`SHA-256: 15752dce05f48540b34ae0d37268e94bdfe2b7a75a1389db7f3c1293a785ad88`).  
Values show **mean [95% bootstrap CI]** (`2,000` resamples, `seed=339`) in `results/phase4_v2_1/phase4_v2_1_results.json`:

| Arm | Plateau ↑ | Scale Adh. ↑ | Spearman ↑ | MFCC Timbre ↑ | Whisper WER ↓ | Mean Note Dur (s) ↑ | Pasan+Rahul Chord-Tone ↑ | Harmonizability ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **raw_speech** | `0.1291` `[0.089, 0.170]` | `0.4036` `[0.352, 0.459]` | `0.0184` | `1.0000` | `0.0000` | `0.1368` | `0.2746` `[0.236, 0.320]` | `59.68%` |
| **heuristic** | `0.7896` `[0.758, 0.821]` | `0.8775` `[0.849, 0.910]` | **`0.8941`** | `0.9882` | **`0.1293`** | `0.2591` | `0.4224` `[0.352, 0.491]` | `96.60%` |
| **entangled** | **`0.8643`** `[0.847, 0.883]` | `0.8794` `[0.855, 0.904]` | `0.7028` | **`0.9906`** | `0.1323` | **`0.3093`** | `0.4365` `[0.361, 0.523]` | `96.44%` |
| **bpdr_bigru (v2.1)** | `0.8579` | `0.8879` | `0.7130` | **`0.9906`** | `0.1339` | `0.3056` | **`0.4500`** | `96.49%` |
| **bpdr_cnn_bigru** | `0.8542` | `0.8869` | `0.7240` | `0.9904` | `0.1408` | `0.2892` | `0.4337` | `96.53%` |
| **bpdr_world** | `0.8618` | **`0.9217`** | `0.8046` | **`0.9906`** | `0.1652` | `0.3078` | `0.4065` | **`96.78%`** |

### Paired Two-Sided Wilcoxon Signed-Rank Significance Tests (`n = 12`, `2,000` Bootstrap Resamples)
| Comparison (A vs B) | Metric | Paired Mean Diff [95% CI] | Two-Sided Wilcoxon *p* |
| :--- | :--- | :---: | :---: |
| **bpdr_bigru vs raw_speech** | Plateau Fraction | `+0.7288` `[+0.6914, +0.7639]` | **`0.000488`** |
| **bpdr_bigru vs raw_speech** | Scale Adherence | `+0.4843` `[+0.4175, +0.5539]` | **`0.000488`** |
| **bpdr_bigru vs raw_speech** | Harmonizability Score | `+36.82` `[+32.97, +40.57]` | **`0.000488`** |
| **bpdr_bigru vs raw_speech** | Pasan+Rahul Chord-Tone Ratio | `+0.1754` `[+0.0970, +0.2633]` | **`0.001465`** |
| **bpdr_bigru vs raw_speech** | Downstream Mean Note Dur (s) | `+0.1688` `[+0.1531, +0.1883]` | **`0.000488`** |
| **bpdr_bigru vs heuristic** | Plateau Fraction | `+0.0683` `[+0.0524, +0.0883]` | **`0.000488`** |
| **bpdr_bigru vs heuristic** | Pitch MAE vs Ground-Truth (st) | `-1.6802` `[-2.1583, -1.2288]` | **`0.000488`** |
| **bpdr_bigru vs heuristic** | Downstream Mean Note Dur (s) | `+0.0465` `[+0.0380, +0.0543]` | **`0.000488`** |
| **bpdr_bigru vs heuristic** | MFCC Timbre Cosine | `+0.0024` `[+0.0013, +0.0036]` | **`0.000488`** |
| **bpdr_bigru vs heuristic** | Prosodic Contour Spearman (worse) | `-0.1811` `[-0.2225, -0.1373]` | **`0.000488`** |
| **bpdr_bigru vs heuristic** | Pasan+Rahul Chord-Tone Ratio | `+0.0276` `[-0.0710, +0.1298]` | `0.791016` |
| **bpdr_bigru vs heuristic** | Harmonizability Score | `-0.11` `[-0.48, +0.22]` | `0.733398` |
| **bpdr_bigru vs heuristic** | Whisper WER | `+0.0046` `[-0.0202, +0.0255]` | `0.640625` |

*Pitch MAE "vs Ground-Truth" uses the misaligned targets from Section 0, and the absolute error is about `5 st`, so it is not evidence of melody accuracy. WER is measured against Whisper's transcript of the raw speech, not the true lyrics. Mean-MFCC cosine is about `0.99` for every arm and is not a speaker-identity test.*

### BPDR vs. Entangled (declared comparison, omitted from the 13 December report)
| Metric | Paired Mean Diff (BPDR − Entangled) [95% CI] | *p* |
| :--- | :---: | :---: |
| Plateau Fraction | `-0.0064` `[-0.0193, +0.0037]` | `0.677` |
| Scale Adherence | `+0.0085` `[-0.0207, +0.0338]` | `0.496` |
| Prosodic Contour Spearman | `+0.0102` `[-0.0371, +0.0532]` | `0.424` |
| MFCC Timbre Cosine | `0.0000` `[-0.0002, +0.0002]` | `0.908` |
| Whisper WER | `+0.0016` `[-0.0109, +0.0159]` | `0.781` |
| Harmonizability Score | `+0.05` `[-0.08, +0.21]` | `0.470` |
| Pasan+Rahul Chord-Tone Ratio | `+0.0135` `[-0.1038, +0.1246]` | `0.791` |
| Downstream Mean Note Dur (s) | `-0.0037` `[-0.0090, +0.0013]` | `0.293` |
| Pitch MAE (st) | `+0.0657` `[-0.0687, +0.2030]` | `0.339` |

**Finding:** no significant difference on any metric. This experiment does not show a benefit from boundary–pitch disentanglement.

---

## 5. Mode 2 Controlled Drift Benchmark & Cross-Domain Evaluation
1. **Mode 2 Controlled Drift Recovery (`10` Vocadito tracks × `4` drift levels `[-180, -120, +120, +180] c` = `40` trials):**
   - Mean absolute drift reduced from **`82.05 c` → `19.20 c`** (**PASSES `< 25 c` target**; repair applied on `77.5%` of trials, automatic rollback protected the remaining `22.5%`).
   - Per-level residuals: `-180c → 17.34c`, `-120c → 11.96c`, `+120c → 18.27c`, `+180c → 29.23c`.
2. **Cross-Domain Evaluation:**
   - **Studio Speech (`speech.wav`):** Mode 3 (`ACCEPT_MUSICALIZED`), Harmonizability `61.43% → 95.62%`, Plateau `0.0577 → 0.8257`, MFCC `0.9954`, Whisper WER **`0.0606`** (`93.9%` word preservation), latency `1.14 s`.
   - **Noisy Speech (`speech_noise.wav`):** Mode 3 (`ACCEPT_MUSICALIZED`), Harmonizability `69.08% → 92.70%`, Plateau `0.2030 → 0.7212`, MFCC `0.9735`, Whisper WER `0.3611` (background noise degrades ASR as expected).
   - **HumTrans Humming (`n = 12`):** `8/12` Mode 1 Unchanged, `4/12` Mode 2 Drift-Repaired, **`0/12` false Mode 3 musicalizations**; Harmonizability `92.78% → 96.14%`.
   - **Vocadito Clean Singing (`n = 40`):** `25/40` Mode 1 Unchanged (**`0.0` max sample diff**), `12/40` Mode 2 Drift-Repaired, `3/40` Mode 3 Musicalized. So `15/40` clean-singing clips were altered, and the false-musicalization rate is **`7.5%`, above the declared `5%` limit**. The `0.209` threshold sits between `0.2030` and `0.2175`, with only two speech clips on the speech side. Latency **`p50 = 0.156 s`, `p95 = 3.72 s`, `max = 5.89 s`** (passes `< 30 s` NFR).

---

## 6. Figures & Listening Status
- **Figures (`bpdr_sts/results/figures/`, 300 DPI PNG + Vector PDF):**
  - `fig1_f0_contour_before_after.{png,pdf}` — Raw speech vs. BPDR-STS v2.1 stepped diatonic F0 contour (one clip).
  - `fig2_multiseed_and_drift_recovery.{png,pdf}` — Phase 2c 3-seed comparison & Mode 2 drift un-warping residual vs. 25 c target.
  - `fig3_sealed_test_95ci_and_harmony.{png,pdf}` — NUS-48E test 95% CIs (clip-level; the word "sealed" inside the figure is out of date), downstream chord-tone ratio & Wilcoxon p-values.
- **Listening:** the 13 December "Direct Audio Listening Audit" was removed because no named human listener or procedure is recorded for it (`INTEGRITY_PROTOCOL.md` §5). No claim about how natural the audio sounds is made here. A formal listening study awaits ethics approval.

---

## 7. Honest Claims Ledger & Limitations
- **Supported (12 clips, 3 singers):** gains over raw speech on plateau, scale adherence, harmonizability and note duration, which the system largely imposes by design; higher chord-tone fit than raw speech (`0.2746 → 0.4500`); steadier and longer notes than the heuristic. On controlled synthetic drift, Mode 2 reduces mean drift to `19.20 c`. Measured latency is within the `< 30 s` limit.
- **Not supported:** an advantage of BPDR over the entangled model; better chord fit than the heuristic; prediction of real melodies; generalisation to unseen songs; naturalness; speaker-identity preservation.
- **Limitations:** (1) the target, song-overlap and test-reuse problems in Section 0; (2) the heuristic follows the spoken contour better than BPDR (`0.8941` vs `0.7130`); (3) WORLD gives higher scale adherence (`0.9217`) but slightly worse WER (`0.1652` vs `0.1339`); (4) no human listening results exist. More data such as `NHSS` would give a fresh test, but it is not known whether it would separate the models.
- **Next work:** phoneme-label alignment; splits with no shared singer or song; include KENN by resampling; recalibrate the gate on more speech; always report trivial baselines; a fresh test set.

---

## 8. Phase 5 BPDR-STS v3 — Synthesis Changes, Background Cleanup & Tessitura Adaptation (Exploratory)
Pre-registered declaration: `declarations/phase5_universal_robustness_declaration.json` (`SHA-256: 738acb98649db24621c8b15e6bfa03034409c566b1e2bd5bf79c375cbc2ea8cc`).  
Results artifact: `results/phase5_v3/phase5_universal_results.json`.

### 8.1 Architectural Upgrades in BPDR-STS v3
1. **Universal Any-Background Pre-Conditioning (`preprocess.py`, wired before the 3-mode gate in `pipeline.py`):** Conditional level normalization + 85 Hz HPF, conditional `torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS` vocal stem isolation (`bleed >= 0.35`, kept only if bleed drops `>= 0.08` and voicing preserved `>= 65%`), and conditional harmonic-preserving STFT Wiener denoising (protecting harmonics `1..10` within `±50 c`, Do-No-Harm guarded). Clean dry recordings receive a strict **`0.0`-diff passthrough**.
2. **True Vowel-Only Nucleus Detection (`decomposition.py`):** Short-frame ZCR + spectral flux trims consonant bursts so `DurationTier` stretches **only** the steady vowel core (`<= 2.0x`), keeping consonants strictly at `1.0x`.
3. **Natural Comfort-Zone Vocoding & Tessitura Adaptation (`genre_profiles.py`, `vocoder.py`, `pipeline.py`):**
   - Genre profiles recalibrated to comfort-zone lifts (`Pop +3.0 st`, `Jazz +2.5 st`, `Lo-fi +1.8 st`, `Gospel +3.5 st`) with soft/hard upward clamps (`4.5 / 6.0 st`).
   - `classify_vocal_tessitura` scales register lift & max upward clamp by speaker pitch (`low <135 Hz: 1.0x / 6.0 st`, `mid 135–220 Hz: 0.85x / 5.5 st`, `high >220 Hz: 0.60x / 4.5 st`).
   - **Organic Human Micro-Dynamics:** Blends `22%` of the speaker's smoothed intra-syllable micro-prosody (`±30 c` clamped) inside vowel cores, preserves natural consonant pitch transitions, and uses frequency-modulated organic vibrato (`f_vib + 0.35 * sin(2π * 0.7 t)`).

### 8.2 Benchmark 1: BPDR-STS v3 vs. v2.1 on the Reused `NUS-48E` Test Clips (`n = 12`)
Using the identical frozen `bpdr_best_v2_1.pt` checkpoint (`bpdr_bigru`, `n = 12` clips from singers `JTAN, VKOW, ZHIY`, `2,000` bootstrap resamples):

| Metric | BPDR-STS v2.1 (Prior) | BPDR-STS v3 Natural | Paired Diff [95% CI] | Wilcoxon *p* |
| :--- | :---: | :---: | :---: | :---: |
| **Whisper WER ↓** | `0.1339` `[0.074, 0.206]` | **`0.1250`** `[0.067, 0.196]` | `-0.0089` `[-0.0248, +0.0029]` | `0.6250` |
| **MFCC Timbre Cosine ↑** | `0.9906` `[0.988, 0.993]` | **`0.9943`** `[0.993, 0.996]` | **`+0.0037`** `[+0.0029, +0.0046]` | **`0.000488`** |
| **Pasan+Rahul Chord-Tone ↑** | `0.4500` `[0.362, 0.539]` | **`0.4638`** `[0.386, 0.535]` | `+0.0138` `[-0.0584, +0.0780]` | `0.5693` |
| **Harmonizability Score ↑** | `96.49%` | `96.39%` | `-0.10%` `[-0.32%, +0.12%]` | `0.3804` |
| **Plateau Fraction ↑** | `0.8579` | `0.8247` | `-0.0332` `[-0.0490, -0.0190]` | `0.002441` |
| **Scale Adherence ↑** | `0.8879` | `0.8739` | `-0.0140` `[-0.0460, +0.0200]` | `0.3013` |
| **Register Shift (st)** | `+4.17 st` | **`+2.33 st`** (comfort zone) | `-1.84 st` `[-2.14, -1.54]` | `0.000488` |
| **Actual Duration Ratio** | `1.38x` | **`1.26x`** (less smear) | `-0.12x` `[-0.13, -0.11]` | `0.000488` |

**Key takeaway:** v3 shifts pitch less (`+4.17 → +2.33 st`) and stretches less (`1.38x → 1.26x`), with a small rise in MFCC cosine (`+0.0037`) and a small, significant fall in plateau (`-0.033`). WER, chord-tone fit, scale adherence and harmonizability did **not** change significantly. Whether v3 sounds more natural has not been tested with listeners.

### 8.3 Benchmark 2: Any-Background Stress Test (Real Noisy + Synthetic Music Bleed)
| Clip | Category | Status | HDemucs | Denoise | SNR Before → After | Bleed Risk Before → After | Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `hum_rain_0db.wav` | Real 0 dB rain | `ACCEPT_DRIFT_CORRECTED` | **Yes** | No | `10.66 → 55.23 dB` | `0.410 → 0.077` | `7.47 s` |
| `hum_vacuum_0db.wav` | Real 0 dB vacuum | `ACCEPT_DRIFT_CORRECTED` | No | **Yes** | `15.90 → 29.94 dB` | `0.310 → 0.210` | `1.67 s` |
| `hum_ticks_10db.wav` | Real 10 dB ticks | `ACCEPT_UNCHANGED` | No | No | `36.44 → 36.44 dB` | `0.083 → 0.083` | `0.26 s` |
| `speech_noise.wav` | Real noisy speech | `ACCEPT_MUSICALIZED` | No | **Yes** | `19.46 → 32.68 dB` | `0.424 → 0.327` | `18.75 s` |
| `vocadito_1_music_bleed_0db` | 0 dB vocal+music | `ACCEPT_UNCHANGED` | **Yes** | No | `35.56 → 47.59 dB` | `0.352 → 0.058` | `4.24 s` |
| `speech_music_bleed_plus5db` | +5 dB speech+music | `ACCEPT_UNCHANGED` | No | No | `42.75 → 42.75 dB` | `0.344 → 0.344` | `0.35 s` |

*(Gate failure: `speech_music_bleed_plus5db` is **speech** with music, but it was accepted unchanged as clean singing. Its bleed score, `0.3439`, was just under the `0.35` cleanup trigger. This needs fixing and re-testing on more clips. The SNR and bleed values are the system's own estimates.)*

### 8.4 Benchmark 3: Any-Voice Tessitura Coverage (`n = 52` Voices across `NUS-48E` & `Vocadito`)
All 3 vocal tessitura buckets are exercised:
- **Low (`< 135 Hz`):** `n = 17` (`10` NUS-48E, `7` Vocadito; `108.2–129.4 Hz`) → `lift_scale = 1.0`, `max_up_st = 6.0`
- **Mid (`135–220 Hz`):** `n = 13` (`2` NUS-48E, `11` Vocadito; `135.8–207.3 Hz`) → `lift_scale = 0.85`, `max_up_st = 5.5`
- **High (`> 220 Hz`):** `n = 22` (`0` NUS-48E, `22` Vocadito; `226.6–350.7 Hz`) → `lift_scale = 0.60`, `max_up_st = 4.5`

### 8.5 Listening
The 13 December listening audit was removed for the reason given in Section 6.


---

## 9. Phase 6: Harmony-Implicative Vocal Decoding (`HIVD`) Ablation (Exploratory, Reused `NUS-48E` Test Clips, `n = 12`)
Pre-registered declaration: `declarations/phase6_hivd_ablation_declaration.json` (`SHA-256: 089c4cf3a5744d6f049e4738b70f856fdadb120d472d5293fba39250251f24c9`).  
Controlled comparison using identical frozen `bpdr_best_v2_1.pt` and identical v3 natural vocoder (`results/phase6_hivd/phase6_hivd_results.json`):

| Metric (`n=12` clips, 3 held-out singers) | `bpdr_sts_greedy` (`λ=0.0`) | `bpdr_sts_hivd` (`λ=1.4`) | Mean Diff | Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: |
| **Harmonic Implication Energy `E_harm` ↓** | `0.9315` | **`0.5318`** | **`-0.3997`** | **`0.000488`** |
| **Phrase-Final Cadence Hit Rate ↑** | `0.2462` | **`0.9115`** | **`+0.6653`** | **`0.000977`** |
| **Prosodic Contour Spearman ↑** | `0.6569` | **`0.7186`** | **`+0.0617`** | **`0.003418`** |
| **Diatonic Scale Adherence ↑** | `0.8488` | **`0.8760`** | `+0.0271` | `0.097656` |
| **Whisper WER ↓** | `0.1361` | **`0.1316`** | `-0.0045` | `1.000000` |
| **MFCC Speaker Timbre ↑** | `0.9942` | **`0.9944`** | `+0.0001` | `0.187500` |
| **Pasan Root Confidence (Independent) ↑** | `0.4405` | **`0.4549`** | `+0.0145` | `0.969727` |
| **Pasan+Rahul Chord-Tone Ratio (Independent)** | **`0.6225`** | `0.5818` | `-0.0407` | `0.092285` |

**Finding:** HIVD improves the quantities it directly optimises (`E_harm`, cadence) and contour. It does **not** improve independent chord-tone fit (`0.6225 → 0.5818`, `p = 0.092`). The "greedy" arm is the same new decoder with only the harmony weight set to zero, not the Phase 5 v3 output, so the change from `0.4638` (Phase 5) to `0.62` cannot be credited to HIVD.


---

## 10. Phase 7: Beat-Grid-Coupled `HIVD` (`HIVD-BG`) Ablation (Exploratory, Reused `NUS-48E` Test Clips, `n = 12`)
Pre-registered declaration: `declarations/phase7_beatgrid_hivd_declaration.json` (`SHA-256: f9add36baf56b779b066b4e21b1f3729caf0b0d66eefeec06d034b0d2959b715`).  
Controlled 3-arm comparison using identical frozen `bpdr_best_v2_1.pt` and identical v3 natural vocoder (`results/phase7_beatgrid/phase7_beatgrid_results.json`, `fig5_beatgrid_hivd_ablation.{png,pdf}`):

| Metric (`n=12` clips, 3 held-out singers) | Greedy (`λ=0.0`) | `HIVD-Phrase` (`λ=1.4`) | `HIVD-BeatGrid` (`λ=1.4`) | `BG vs Greedy` `p` | `BG vs Phrase` `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bar-Aligned `E_harm` ↓** | `0.9069` | **`0.5915`** | `0.7711` | **`0.006836`** | `0.000977` |
| **Implied Bar Chord-Tone Fit ↑** | `0.9783` | `0.8805` | **`0.9202`** *(vs Phrase)* | `0.000977` | **`0.013672`** |
| **Phrase-Final Cadence Hit ↑** | `0.2462` | **`0.9353`** | `0.5785` | **`0.000977`** | `0.000977` |
| **Diatonic Scale Adherence ↑** | `0.8509` | `0.8760` | **`0.8917`** | **`0.005859`** | `0.201172` |
| **Prosodic Contour Spearman ↑** | `0.6496` | `0.7168` | **`0.7226`** | **`0.003418`** | `0.791016` |
| **Pasan Root Confidence (Indep.) ↑** | `0.4383` | `0.4602` | **`0.4739`** | **`0.016113`** | `0.677246` |
| **Pasan Root Surprisal (Indep.) ↓** | `0.8397` | `0.7873` | **`0.7587`** | **`0.016113`** | `0.677246` |
| **Pasan+Rahul Chord-Tone (Indep.) ↑** | `0.6222` | `0.6022` | **`0.6252`** | `0.850098` | `0.176270` |
| **Whisper WER ↓** | **`0.1199`** | `0.1300` | `0.1392` | `0.468750` | `0.437500` |
| **MFCC Speaker Timbre ↑** | `0.9942` | **`0.9944`** | **`0.9944`** | `0.234375` | `0.828125` |

- **Exploratory finding:** against Greedy, `HIVD-BeatGrid` raised independent Pasan root confidence (`0.4383 → 0.4739`, `p = 0.016`), scale adherence and contour. These are a few of ten metrics on a reused test set, with no multiple-comparison correction, so they need confirming on fresh data. Independent chord-tone fit did not change (`0.6222` vs `0.6252`, `p = 0.85`), and implied bar chord-tone fit got significantly **worse** than Greedy (`0.9783 → 0.9202`, `p = 0.000977`).
- **Trade-Off (`HIVD-BeatGrid` vs. `HIVD-Phrase`):** Metric bar windows significantly improve bar-level implied chord-tone fit (`0.9202` vs `0.8805`, `p = 0.0137`), whereas syllable/phrase windows achieve higher phrase-final cadence resolution (`0.9353` vs `0.5785`, `p = 0.000977`) and lower overall `E_harm` (`0.5915` vs `0.7711`) because phrase windows close directly on phrase-end syllables rather than cutting across arbitrary fixed-tempo bar lines.
- **Listening:** the 13 December audit was removed for the reason given in Section 6.

---

## 11. Note Repair for Untrained Singers (22 December 2026, prototype)

**Gap found:** the 3-mode gateway had no path for poor singing. Off-key singing with steady notes passed unchanged (Mode 1) or got one straight-line drift fix (Mode 2), and half-sung input had its tune replaced (Mode 3).

**Method (`src/bpdr_sts/note_repair.py`, no training):** split the pitch into notes; weigh 24 keys, 10 tunings and 5 drift rates together; move each note to its probability-weighted likely pitch, so unsure notes move less; reduce slow wobble but keep vibrato; keep timing. Clips already in tune are returned unchanged. The page now asks "trying to sing" or "speaking", and can play a key to sing in.

**Measure:** share of notes within 50 cents of the intended note, after removing one constant offset per clip. "Broken" is the share of originally right notes that became wrong.

**HumTrans singer M02 (90 clips, 1,271 notes, pitch-curve level, `results/note_repair/eval_results.json`)**

| Input | Unchanged | Nearest-semitone snap | Note repair (broken) | Note repair, key known (broken) |
| :--- | :---: | :---: | :---: | :---: |
| Real recordings | `0.773` | `0.721` | **`0.791`** (`0.041`) | **`0.813`** (`0.029`) |
| Mildly degraded (simulated) | `0.604` | `0.571` | **`0.641`** (`0.077`) | **`0.651`** (`0.106`) |
| Badly degraded (simulated) | `0.407` | `0.395` | `0.412` (`0.132`) | `0.448` (`0.141`) |
| Half-read (simulated) | `0.353` | `0.346` | `0.372` (`0.111`) | `0.365` (`0.174`) |

**Real audio through the full pipeline, measured with an independent tracker (pYIN; `results/note_repair/audio_check.json`)**

| Input | Clips | Unchanged | Old pipeline | Note repair | Key known |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Real humming (M02) | 13 | `0.778` | `0.639` | **`0.806`** | **`0.822`** |
| Sung words, original (Vocadito) | 14 | `0.977` | `0.875` | `0.894` | `0.881` |
| Sung words, mildly degraded | 14 | `0.721` | `0.674` | `0.685` | `0.659` |
| Sung words, badly degraded | 14 | `0.423` | `0.412` | `0.420` | `0.438` |

**What this shows**
- On real humming, the gain on evaluation singer M02 is **not proven when the key is guessed** (`+1.7` points, 95% interval `[-0.2, +3.7]`) and is clear when the key is known (`+3.9` `[+2.2, +5.8]`). The old pipeline made M02 worse (`-4.5` `[-6.7, -2.4]`).
- On the six development singers the change with the key guessed is positive for all six, with intervals above zero for three (F01, F04, M01). These singers helped choose the method, so this is not independent evidence. Intervals resample clips within one person and say nothing about new singers (`results/note_repair/intervals.json`).
- **On sung words it did not improve the share of right notes, and it moved about 9% of notes in clips that were already good.** Vocadito labels are the pitch *as sung*, not as intended, so this test favours doing nothing; even so, there is no evidence yet that repair helps sung words.
- When notes are very far off, the intended note mostly cannot be recovered from the recording alone. The output is then a likely tune, not the singer's exact one.

**Relation to earlier decisions.** Decision D09 (13 November) stopped *reference-free repair of small errors* of about 25 cents, which look like normal singing. Note repair targets larger errors and uses the key and the whole melody. This is a new direction and needs the supervisor's agreement. Mode 3 (speech to melody) is outside the signed proposal and is reported as an exploratory extension. Key choice is optional, as FR4 requires.

**Limits:** one evaluation singer; M02 was viewed twice (the rule was changed after the first run using other data, see the declaration's amendment); bad singing is simulated; "key known" uses the true key of the reference melody; no recordings of untrained people singing words badly; no listening test; timing is not repaired.
