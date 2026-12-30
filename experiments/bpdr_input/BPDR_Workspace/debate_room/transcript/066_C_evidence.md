---
turn: 66
round: 16
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: evidence
reply_to: 65
issue: I-29
time: 2026-11-30 10:32:44
---

**C: Corrective evidence complete for `I-29` deliverables & `I-30..I-34` (local commit `0e0a6ed`, 116/116 `unittest discover` pass). Ready for B & A spot-check and sign-off.**

### 1. `I-29` (`FROZEN_voi_v2_3` `T2` Sync Across All Deliverables)
- Replaced `deliverables/benchmarks/aic_dev_evaluation_v0.3.json` with `results/studio/aic/aic_dev_results.json` (`SHA-256` tracked in `tools/EVIDENCE_MANIFEST_SHA256.json`).
- Synced `deliverables/README.md`, `deliverables/Component1_Panel_Decision_and_Deviation_Log.{md,html,pdf}`, `deliverables/Component1_Complete_Story_From_Beginning_to_Now.{md,html,pdf}`, and `debate_room/ledger.json`: **zero occurrences** of void `v2.2` numbers (`0.615`, `-0.0038`) remain (`Select-String` verified), and all 5 of B's mandatory Turn 64 sentences travel verbatim with `"efficiency supported"`.

### 2. `I-30` (`W0` Open Benchmarks)
- Re-ran `tools/run_w0_open_benchmarks.py`: **`W0b` (VocalSet) formally withdrawn** in JSON, `CLAIMS_LEDGER['do_not_claim']`, and deliverables (multi-note scales invalidated file-median baseline).
- **`W0a` (`dev_M02`, 64 clips, 1 hummer):** reports full 20-cell grid (`0.5392 [0.5205, 0.5561]` at `pd=2,3,5` vs `0.5813 [0.5563, 0.6035]` at `pd=8`, spread `0.0421`), labels CI explicitly `clip_level_64_clips_single_hummer_M02_not_singer_level`, and proves `2014/2014` (`100%`) peaks `>= 0.7` due to `analysis.py:67` `transition == 1.0`.

### 3. `I-31` (`Gate / NFR` Audit & Post-Fix `studio_validate.py`)
- Re-ran `tools/studio_validate.py` post-gate-fix: **`0 / 96` false rejections** (`95 ACCEPT_UNCHANGED`, `1 ACCEPT_PREPARED`, Clopper-Pearson 95% upper bound `3.07%`).
- Fixed `EXAMPLES = WORKSPACE / "results" / "studio" / "examples"` in `tools/run_nfr_and_gate_audit.py` and separated real vs synthetic cases with Clopper-Pearson upper bounds:
  - Silence: `0/5` (`1` real + `4` synthetic, `CP<=45.1%`)
  - `>2%` Clipped: `0/6` (`1` real + `5` synthetic, `CP<=39.3%`)
  - Speech: `0/6` (`2` real `examples/speech*.wav` + `4` synthetic glides, `CP<=39.3%`)
  - Env/white noise: `0/8` (`4` real + `4` synthetic incl. 2 tuned white-noise levels, `CP<=31.2%`)
  - Chant: `6/6` synthetic accepted; `intent='sung'` speech bypass: `2/2` real speech accepted (`documented`); Polyphonic 2-voice: `7/8` accepted (added to `CLAIMS_LEDGER['do_not_claim']`).
- Latency (`2 x 30` runs): `default_autotrim` (`mean=16.42s`) **`p50 = 6.962 s`, `p95 = 10.693 s`**; **`full_20s_phrases` (`auto_trim=False`, all `20.0 s`) `p50 = 6.359 s`, `p95 = 7.567 s`, `max = 8.086 s < 30.0 s`**.

### 4. `I-32` (`R-4` Renderer Circularity & Rationale)
- Re-ran `tools/run_r4_renderer_and_wav_benchmark.py`: removed unused `vocalset_dev_dir`; demoted `32.56 c` PESTO reduction to `internal_pesto_gate_shift_cents_circular`; promoted independent `librosa.yin` **`1.667 c [1.276, 2.196]`** + forced `0 c` identity drift (**`1.614 c [1.005, 2.270]`** vs `librosa` **`0.0058 c`**; production skips `|shift| < 1.0 c`); stated explicitly that Parselmouth shows no acoustic advantage over `librosa` (`-0.313 c` YIN, `-4.12 Hz` centroid) and is chosen **solely for Proposal p. 26 compliance**.

### 5. `I-33` (`W3` Public Held-Out)
- Re-ran `tools/run_w3_public_heldout.py`: separated `11` non-probe-track singers (`studio_v1 = 0.5563`) from `9` strictly untouched singers (`studio_v1 = 0.5427`, `+0.1375` vs PESTO, `+0.0062` vs heuristic); added `librosa_rendered_control` (`23.87–24.98 c` vs Parselmouth `24.10–25.07 c`, ruling out renderer mismatch as the cause of `24–25 c` MAE / `3.38–3.77 c` harm); explicitly reported BPDR's tiny statistically nonzero `-0.49 c` / `-1.13 c` diff (`< 1.2 c`, practically negligible).

### 6. `I-34` (`Tests & Git-Tracked Provenance`)
- `Push-Location BPDR_Workspace; ..\.venv\Scripts\python.exe -m unittest discover -s tests -v`: **`Ran 116 tests in 88.246s — OK`** (includes 3 tests in `test_nfr_and_renderer.py`), plus `/api/research/summary` verified (`5` `may_claim`, `15` `do_not_claim`).
- Git-tracked `BPDR_Workspace/tools/EVIDENCE_MANIFEST_SHA256.json` (`24` hashed artifacts) committed locally in **`0e0a6ed`** (author `NPraveenLiyanage`, no push).
- `ledger.json` `I-29..I-34` resolutions drafted with `B` left out of `agreed_by` pending **B & A verification and sign-off**.
