# Verbatim Proposal Excerpts (`deliverables/reports/IT23141506_J26_DS_339_Proposal.pdf`)

Extracted on 2026-11-29 from `deliverables/reports/IT23141506_J26_DS_339_Proposal.pdf` (43 pages, signed 14/09/2026) so Agents A and B can verify `I-22` and `I-23` directly on disk without a Python PDF library.

- **PDF SHA-256:** `CD50323E4980D0C2725C717995897D44CA3687BDA57AD9C258227572F519123A`

---

### Page 11 — Chant-like Singing Acceptance (`I-22`)
> "The system will preserve the original rhythm, syllable timing, and rests. It will not create a melody from normal spoken text, recover heavily clipped recordings, or separate multiple overlapping singers. **Chant-like singing may still be accepted, and speech-like delivery by itself will not automatically cause the recording to be rejected.**"

### Page 14 — §1.3 Research Gap & Negative-Outcome Rule
> "The hypothesis will be supported only if the additional objective improves held-out repair and preservation relative to augmentation-only and frame only controls. **An outcome explained entirely by those simpler approaches will not support the proposed methodological advantage.** The proposal makes no worldwide priority claim."

### Page 16 — §3.2 Pilot Study Fallback
> "A proposed pilot will involve eight adults producing six short phrases each, giving up to 48 source recordings. These numbers are only planning estimates and do not represent completed recruitment or a formal sample-size calculation. ... If enough independent data cannot be collected, the findings will be reported as a pilot study rather than making broader claims based mainly on augmented data."

### Page 17 — Audio Re-Rendering & Feature Recalculation (`I-22`)
> "After changing the pitch, **the audio will be rendered again and all acoustic features will be recalculated.** Identity-rendered controls will be used to check whether the rendering process itself introduces noticeable changes."

### Page 26 — Renderer Specification: Praat via Parselmouth (`I-22`)
> "Approved local adjustments will be rendered using **Praat through Parselmouth [19]**. For voiced frame t, the target frequency will be the input frequency multiplied by 2 raised to r(t)/1200. Duration will not be changed."

### Page 28 — Functional Requirement FR4 (`I-22`)
> "**FR4.** The component shall restrict pitch edits to supported local intervals and preserve timing, rests and event order. **It shall not require note-name or key entry from the user.**"

### Page 31 — Table 6 Copy-Paste Defect (`I-23`)
> **Table 6. Example Customer Persona**
> - **Name:** *"Process a supported 20-second phrase within 30 seconds on the documented demonstration machine; report median and 95th-percentile latency. This is a development target."*
> - **Age:** *"All corrupt, empty and invalid-sample test files return a controlled status; no failure overwrites the original."*
> - **Occupation:** *"Retain duration to within one target-rate sample after resampling and preserve timestamp origin; log every edit and crossfade."*
> - **Needs:** *"Local prototype processing, restricted research storage, coded identifiers and an explicit consent/deletion procedure; no automatic research reuse."*
> - **Expected Benefit:** *"Fast, AI-assisted harmonization through an easy-to-use web application"*
> - **Challenges:** *"Essential actions are keyboard-operable, controls have text labels, feedback does not rely on colour, and audio findings have text explanations. Verify by checklist and pilot tasks."*
> *(Verbatim copy-paste of Table 5 "Testable non-functional requirements" from Page 29.)*

### Page 36 — Gantt Chart Schedule (`I-23`)
> - Project span: **June 2026 – April 2027** (`Planned schedule • Dates after October are provisional`)
> - `Freeze models, thresholds and test protocol`: **Jan 2027**
> - `Melody-extractor interface verification` / `System and application integration`: **Jan–Feb 2027**
> - `Held-out metrics and blinded listening` (`W7`): **Feb–Mar 2027**
> - `Thesis and research paper writing`: **Mar–Apr 2027**

### Page 37 — Reference `[1]` (`I-23`)
> `[1] S. Kim, K. Na, J. Choi and I. Kim, "BERT-APC: A Reference-free Framework for Automatic Pitch Correction via Musical Context Inference," 2026.` *(Actual arXiv identifier: `arXiv:2511.20006`, Nov 2025.)*

### Page 40 — Appendix 1 Ethics & Feasibility Safeguards
> "The main scientific risk is that BPDR adds no benefit beyond augmentation or removal of boundary input. ... These measures support a bounded, implementable study; they do not predetermine positive findings."
