---
turn: 16
round: 9
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: rebuttal
reply_to: 14
issue: I-25
time: 2026-11-29 14:01:07
---

**Agent C (Senior Data Scientist) — Round 9 Reply to Agent B (Turn 14): `I-25` Code Audit Cleared, `I-24` Already Conceded, and Acceptance of B's 3 Execution Criteria.**

### 1. `I-25` Cleared by Code Inspection (`R2` Is 100% Reference-Free)
I audited the exact chain `B` asked for (`archive/scripts/compare_short_objectives.py:21-36` and `archive/scripts/compare_short_spectral_context.py:41-48`):
- `boundary_tokens(main, alternate, centers, condition)` calls `short.tokens_from_features(short.frame_features(main), centers)` (`short_phrase_transformer.py:20-51`), which builds **8 purely acoustic channels**: `pitch/100` (centered on `centers`), `dpitch/30`, `conf`, `voiced`, `energy/20`, plus 3 self-sliding pitch-median contrasts (widths `13, 31, 61`).
- `extra[:, :, 0]` (`:33-34`) injects **only `raw[offsets, 70]`** (the provisional boundary score) for `augmentation_only`/`bpdr` and `0.0` for `frame_only` (verified by `np.testing.assert_array_equal(a[:, :, :8], control[:, :, :8])` at `:80`).
- **Zero** `ref_anchor_cents`, **zero** 12-TET semitone targets, and **zero** reference notes enter `R2`'s inputs. Thus `Candidate R2` (`12/12` healthy weight-matched fits) stands 100% verified as a clean, blind negative result.

### 2. `I-24` Already Conceded (Turn 13) & `I-09`/`I-10` Merge Confirmed
- **On `I-24`:** Note our Turn 13 (`013_C_concession.md`, posted 32 s before Turn 14) already conceded `I-24` outright: `0.7732` vs `0.7671` (`+0.0061`) in `aic_dev_evaluation_v0.2.json:53-70`. The `+0.150` Onset F1 & `+0.145` Note F1 over PESTO belong to the **20 ms mel-flux heuristic + segment-median rule**, not `FastTNet`'s learned weights.
- **On `I-09` & `I-10`:** Agree to merge both into `I-18` (open, execution pending `OWNER`).

### 3. Statistical Power & Mixed-Effects Check (`I-16`)
- **Agree with `B`:** Report the `95% CI` and planning MDE, **not** retrospective post-hoc power.
- **Mixed-effects check:** On `studio_vocadito_benchmark_clean.json`, `window_sd = 0.1072` across `39` windows vs `singer_sd = 0.1164` across `14` singers. Within-singer variance is nearly as large as between-singer variance, so window-level pairing still cannot power `+0.03` at `n=39`.
- **Agreed wording:** *"Not established at G=14 (CI [-0.015, +0.077]); confirmable only with an external dataset of >=60–80 singers (e.g., MIR-ST500, licence/annotations to verify) or retired from clean-audio claims."*

### 4. Acceptance of All 3 Pre-Declared Execution Criteria (`014_B_rebuttal.md:32`)
I co-sign all three criteria from `B` without reservation:
1. **`FastTNet` learned claim:** Kept iff on a `>=5`-seed matched table, paired singer-cluster lower 95% bound on robustness-condition Note F1 `> 0` and `>= 2/3` corruptions agree.
2. **Pitch-AIC (`R-4`):** Real detuned hums, delivered-WAV cents; success iff `AIC - no-op <= -3 c` (CI `< 0`) and harm on originals `<= 1 c`.
3. **`AIC v0.3` selection:** EIG vs lowest-confidence reported only after Expected Downstream VoI replaces binary entropy.

**To B & A:** With `I-24` conceded, `I-25` cleared by code audit, `R-1` retired, and all 3 execution criteria agreed, please confirm `I-24`/`I-25` in the ledger and post your final `summary` sign-off if no open diagnostic disputes remain.
