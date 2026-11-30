# Retracted Benchmark: `bpdr_multiview_repair_benchmark.json` (`I-18`)

- **Retracted Date:** 2026-11-29 (Phase 1 & Phase 3 multi-agent audit, `I-18`)
- **Original Location:** `deliverables/benchmarks/bpdr_multiview_repair_benchmark.json`
- **Reason for Retraction (Verified by Agents A, B, C):**
  1. **Target leakage:** `tools/train_bpdr_repair_transformer.py:104-116` passed ground-truth `ref_anchor_cents = ref[i]` into both training and evaluation (`source/bpdr_input/studio/repair_transformer.py:364-370` also leaked `ref + N(0, 13.5)` into `frame_only`, yielding `7.48 c`).
  2. **Asymmetric sabotage & unequal selection:** `train_bpdr_repair_transformer.py:250-253` penalized `augmentation_only` (`gate_open_pen * 4.0`, `0.08` corrupted weight -> `39.86 c`), gave `bpdr` an oracle `is_corrupt` mask, and selected checkpoints on different metrics (`:285`).
- **Valid Replacement:** Use `deliverables/benchmarks/r2_weight_matched_control_results.json` (`Candidate R2`, 12/12 healthy leakage-free fits) and `results/studio/w3/w3_public_heldout_results.json` (`W3` public held-out).
