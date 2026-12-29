# Supervisor Research Addendum Brief: BPDR-STS

**To:** Prof. Dilshan De Silva & Prof. Samantha Thelijjagoda  
**From:** Liyanage L. N. P. (`IT23141506`) — Component 1 (`J26-DS-339`)  
**Date:** December 12, 2026  

---

## 1. Why This Update Is Proposed
In Phase 1, we rigorously tested the original hypothesis—reference-free micro-pitch repair (`±25 cents`) on already-sung recordings (`Candidate R2`, 12/12 healthy fits, `W3` 20 held-out singers)—and established an **honest negative result**: blind micro-pitch repair is information-limited (`AUROC 0.62–0.64`, `~10%` verified repairs) because natural singing varies by `19–25 c`.

Meanwhile, a major real-world gap remains unsolved in `J26-DS-339`:
- Non-musician users frequently provide **spoken lyrics or speak-singing** (gliding pitch, irregular syllable timing, no steady pitch plateaus).
- Component 1 currently rejects these inputs (`RERECORD_REQUIRED`), and downstream Components 2–4 (**Vishwa → Pasan → Rahul**) cannot harmonize non-singers.

## 2. Proposed Direction: `BPDR-STS` (Score-Free Speech-to-Singing Musicalization)
We propose applying the proposal's **BPDR (Boundary-Pitch Disentangled Representation)** to **score-free speech-to-singing musicalization**:
- **Input:** Raw user voice (clean singing, amateur singing, or speech/speak-singing).
- **Gate (Do-No-Harm):** Clean singing passes through **unchanged** (`0.0` sample diff).
- **BPDR-STS Path (for speech/speak-singing):** Disentangles **Boundary/Duration Restructuring** (stretching vowel nuclei onto musical rhythm while keeping consonant onsets crisp) from **Boundary-Conditioned Pitch Plateau Realization** (converting spoken intonation into steady, scale-coherent sung plateaus), then re-synthesizes the user's **own voice** as `accepted.wav`.

## 3. Zero Overlap With Teammates & High System Impact
- Component 1 still outputs **only vocal audio (`accepted.wav`)**—never notes, key, beats (Vishwa), functional chords (Pasan), or chord refinements (Rahul).
- Because `accepted.wav` is transformed into singable audio and mixed directly with Pasan + Rahul's chords (`combined.wav`), **every downstream stage benefits automatically**.

## 4. Real Paired Datasets & Immediate Phase 0 Gate
- **Datasets:** **NHSS** (100 paired spoken/sung songs, singer-disjoint train/val/test), **NUS-48E** (48 paired songs, strictly held-out cross-dataset test), and **Vocadito** (clean-singing do-no-harm control).
- **Immediate Week 1 Gate (Phase 0):** Test Parselmouth TD-PSOLA vs. WORLD vocoder re-synthesis quality and prosody preservation on spoken audio before committing to full neural training.
