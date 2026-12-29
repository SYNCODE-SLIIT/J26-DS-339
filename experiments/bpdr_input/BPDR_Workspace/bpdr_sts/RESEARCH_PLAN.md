# BPDR-STS Research Plan: Boundary-Pitch Disentangled Score-Free Speech-to-Singing Musicalization

**Project:** `J26-DS-339` — *Genre-Aware Automatic Vocal Melody Harmonization Using Hierarchical Deep Learning*  
**Component 1:** *Vocal Input Validation, Boundary-Pitch Disentanglement, and Score-Free Speech-to-Singing Musicalization*  
**Researcher:** Liyanage L. N. P. (`IT23141506`)  
**Supervisors:** Prof. Dilshan De Silva & Prof. Samantha Thelijjagoda  
**Institution:** Sri Lanka Institute of Information Technology (SLIIT) — B.Sc. (Hons) in IT (Data Science)  
**Date:** December 12, 2026  

---

## 1. Executive Summary & Continuity with the Signed Proposal

In the signed research proposal (`IT23141506_J26_DS_339.pdf`), Component 1 introduced **BPDR (Boundary-Pitch Disentangled Representation)** to stabilize raw amateur vocal recordings before downstream melody extraction and chord harmonization.

### Phase 1 Honest Negative Result (Empirical Motivation)
Rigorous weight-matched three-arm experiments (`Candidate R2`, 12/12 healthy fits) and public held-out evaluations (`W3`, 20 pooled singers across Vocadito and VocalSet) established an honest negative result:
- **Reference-free blind repair of small pitch errors (`±25 cents`) on already-sung audio is information-limited.** Natural singing already fluctuates by `19–25 c` from nominal note targets, so blind micro-pitch detection achieves only `0.62–0.64` AUROC and all four tested model families (Transformer, GRU, TCN, ExtraTrees) tie around `~10%` verified repairs (`24.1–25.1 c` MAE on `+25 c` shifts).
- Meanwhile, everyday non-musicians who want AI accompaniment frequently **speak, chant, or speak-sing** their ideas with gliding, non-plateau pitch contours. Today, Component 1's quality gate rejects them (`RERECORD_REQUIRED`).

### The Pivot: From Unidentifiable Micro-Repair to `BPDR-STS`
We retain the Phase 1 negative result as empirical motivation and pivot **BPDR** to the exact domain where boundary–pitch disentanglement is both **identifiable** and **essential**:

> **BPDR-STS:** *Score-free, prosody-preserving vocal musicalization* that transforms raw speech or speak-singing into a **harmonizable singing waveform (`accepted.wav`)** of the user's own voice—without requiring a target musical score or reference melody—while passing clean singing through unchanged (**do-no-harm**).

Why **BPDR** is the right inductive bias for Speech-to-Singing (STS):
- **Speech / Speak-Singing** exhibits fast, irregular syllable boundaries (`150–250 ms`) and **continuously gliding F0** inside every syllable.
- **Singing** of the same lyrics stretches vowel nuclei onto **musically regular note boundaries (`B_sing`)** and stabilizes intra-syllable F0 glides into **piecewise-steady, scale-coherent pitch plateaus (`P_sing`)**.
- An entangled frame-level model blurs pitch glides across consonant onsets and degrades lyric intelligibility. Disentangling **Boundary/Duration Restructuring (`z_B → B_sing`)** from **Boundary-Conditioned Pitch Plateau Realization (`z_P | B_sing → P_sing`)** preserves crisp consonants, speaker timbre, and relative prosodic contour while producing a singable vocal waveform.

---

## 2. Non-Overlap Contract Across `J26-DS-339`

Component 1 operates strictly in the **audio-to-audio** domain and never invades downstream musical ownership:

| Stage | Owner | Input → Output | Strict Boundary |
| :--- | :--- | :--- | :--- |
| **Component 1 (This Work)** | **Praveen (`IT23141506`)** | **Raw User Voice → `accepted.wav` + provenance** | Outputs vocal audio only. Does **not** output final MIDI notes, key/mode, beat grid, or chords. |
| **Component 2** | **Vishwa** | `accepted.wav` → Structured Melody Events | Owns note transcription, onsets/offsets, tempo/beats, key/mode, and harmony features. |
| **Component 3** | **Pasan** | Melody + Beats + Key + Genre → Roman-Numeral Plan | Owns functional harmonic planning (`I, V, vi, IV`). |
| **Component 4** | **Rahul** | Melody + Roman Plan + Genre → Refined Chords | Owns detailed chord extensions and transitions. |
| **System Render** | **Orchestrator** | `mix(accepted.wav, refined_chords.wav)` → `combined.wav` | Mixes Component 1's `accepted.wav` directly with Pasan + Rahul's chords. |

Because Component 1 outputs a **harmonizable vocal waveform (`accepted.wav`)**, downstream gains propagate automatically through the existing `Vishwa → Pasan → Rahul` pipeline without requiring teammates to rewrite their interfaces.

---

## 3. Datasets & Singer-Disjoint Split Strategy

No synthetic-only shortcuts. All modeling and evaluation use real paired speech/singing corpora plus a clean-singing control set:

1. **NHSS (*Naturalistic Human Speech and Singing*, Sharma et al., 2021):**
   - 100 pop songs, 10 singers (5M/5F), **exact paired spoken and sung recordings** of identical lyrics with phoneme/word alignments.
   - **Role:** Primary **singer-disjoint** training, validation, and held-out test set.
2. **NUS-48E (*NUS Sung and Spoken Lyrics Corpus*, Duan et al., 2013):**
   - 48 songs, 12 singers, **exact paired read speech and sung recordings** with phoneme alignments.
   - **Role:** Strictly held-out **cross-dataset generalization test set** (never used for training or hyperparameter tuning).
3. **Vocadito (existing workspace dataset):**
   - Solo amateur and trained singing.
   - **Role:** **Do-No-Harm Control Set** verifying that clean singing (`plateau_fraction >= threshold`) passes through unchanged (`0.0` sample diff).

---

## 4. `BPDR-STS` System Architecture

```text
Raw User Voice (WAV)
   │
   ▼
[1. Vocal Musicality & Quality Gate]
   ├── Silence / Clipping (>2%) / Low Voicing (<10%) ──► REJECT (located re-record guidance)
   ├── Clean Singing (high pitch plateau fraction) ───► CLEAN_SINGING (0.0 diff passthrough)
   └── Speech / Speak-Singing (low plateau fraction) ─► SPEECH_OR_SPEAK_SINGING (BPDR-STS)
                                                            │
   ┌────────────────────────────────────────────────────────┴────────────────────────────────────────┐
   ▼                                                                                                 ▼
[2a. Acoustic Decomposition]                                                    [2b. Disentangled BPDR Encoder]
 • Spectral envelope + aperiodicity (timbre/lyrics)                              • Boundary Stream (z_B):
 • Raw spoken F0 + voicing (independent tracker)                                   syllable onsets, vowel cores,
                                                                                   energy nuclei
                                                                                 • Pitch Stream (z_P):
                                                                                   speaker-normalized relative F0
                                                                                   contour & intra-syllable slope
   │                                                                                                 │
   │                  ┌──────────────────────────────────────────────────────────────────────────────┤
   │                  ▼                                                                              ▼
   │        [3a. Boundary / Duration Head]                                                [3b. Pitch Plateau Head]
   │         Maps spoken syllable durations →                                              Conditioned on B_sing + z_P:
   │         musical note durations B_sing                                                 predicts piecewise-steady,
   │         (stretches vowel cores, preserves                                             scale-coherent sung F0
   │          crisp consonant onsets)                                                      plateaus P_sing (+ vibrato)
   │                  │                                                                              │
   └──────────────────┴──────────────────────────────────────────┬───────────────────────────────────┘
                                                                 ▼
                                            [4. Timbre-Preserving Vocal Re-Synthesis]
                                             Time-warp vowel cores via B_sing + apply
                                             P_sing F0 (Parselmouth TD-PSOLA / WORLD /
                                             or neural vocoder if Phase 0 requires)
                                                                 │
                                                                 ▼
                                      Musicalized Singing Audio (accepted.wav) ──► Vishwa → Pasan → Rahul
```

---

## 5. Publishable Experimental Design

### Matched Baselines & Ablations
1. **Raw Input (No Component 1):** Unmodified speech/speak-singing passed to Vishwa → Pasan → Rahul.
2. **Heuristic Scale-Snap Baseline:** Rule-based syllable extraction + diatonic scale snapping + PSOLA/WORLD synthesis (Phase 0 baseline).
3. **Entangled Frame-Level Baseline (No BPDR):** Parameter-matched Transformer/BiGRU predicting frame-level F0 + time warp directly without boundary–pitch disentanglement.
4. **BPDR-STS Ablations:**
   - `BPDR Pitch-Only` (stabilize pitch plateaus, no musical duration warp)
   - `BPDR Duration-Only` (musical vowel stretching, raw pitch contour)
   - `Full BPDR-STS` (joint boundary/duration restructuring + boundary-conditioned pitch plateau realization)

### Four-Pillar Evaluation Metrics (All Non-Circular)
1. **Singability:**
   - `plateau_fraction` (fraction of voiced frames in steady plateaus within `±40 c` for `>= 150 ms`)
   - Median intra-syllable F0 standard deviation (`cents`, lower = steadier notes)
   - Diatonic scale adherence (`%` of syllable medians within `±25 c` of best-fit diatonic scale)
   - Melodic interval distribution distance vs. real NHSS/NUS-48E singing
2. **Intent & Identity Preservation:**
   - **Prosodic contour correlation:** Spearman `ρ` between spoken syllable relative pitches and musicalized syllable relative pitches
   - **Speaker similarity:** Cosine similarity of speaker embeddings (e.g., ECAPA-TDNN / Resemblyzer) before vs. after synthesis
   - **Lyric intelligibility:** Word Error Rate (WER) via pretrained ASR (e.g., Whisper) before vs. after synthesis
3. **Downstream Pipeline Impact (`Vishwa → Pasan → Rahul`):**
   - Extracted note count & pitch stability (Vishwa stage)
   - Melody–chord compatibility on strong beats (Pasan/Rahul stages)
4. **Human Listening Evaluation (Blinded MOS, post-ethics):**
   - 5-point MOS across *Sounds Like Singing*, *Voice Naturalness*, *Lyric Clarity*, and *Harmony Fit* on both solo `accepted.wav` and mixed `combined.wav`.

---

## 6. 10-Week Phased Execution Roadmap & Go/No-Go Gates

| Phase | Timeline | Deliverables | Go / No-Go Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0: Vocoder & Decomposition Feasibility** | Week 1 | `bpdr_sts` core package, pre-registered `phase0_feasibility_declaration.json`, Parselmouth TD-PSOLA vs. WORLD synthesis test on `speech.wav` + `clean_hum.wav` | `speech.wav` plateau fraction increases by `>= +0.25`, Spearman contour `>= 0.70`, `clean_hum.wav` passes untouched (`0.0` diff), audio is recognizably intelligible. If WORLD/PSOLA degrades timbre severely, upgrade Step 4 to a neural vocoder. |
| **Phase 1: Paired Data & Alignment Pipeline** | Weeks 2–3 | Acquire NHSS & NUS-48E; build singer-disjoint splits + phoneme/syllable alignment & SHA-256 manifests | Zero singer overlap across splits; verified alignment audit. |
| **Phase 2: Baselines & Neural `BPDR-STS`** | Weeks 4–6 | Train & tune Heuristic, Entangled Frame-Level, and `BPDR-STS` (plus ablations) on NHSS dev splits | `BPDR-STS` outperforms Heuristic & Entangled baselines on Singability + Preservation on NHSS validation singers. |
| **Phase 3: End-to-End Integration & Downstream Eval** | Weeks 7–8 | Wire `BPDR-STS` into Component 1 `accepted.wav` & `pp1_demo` / web UI; run `Vishwa → Pasan → Rahul` + Vocadito do-no-harm control | Statistically significant downstream melody–chord compatibility gain over Raw; `< 30 s` latency NFR met. |
| **Phase 4: Confirmatory Held-Out Test, MOS & Paper** | Weeks 9–10 | Single confirmatory run on held-out NHSS test + NUS-48E; blinded MOS study (once ethics approved); thesis & conference manuscript | All claims backed by SHA-256 manifests, singer-level 95% bootstrap CIs, and honest limitations. |
