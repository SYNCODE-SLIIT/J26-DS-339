---
turn: 61
round: 16
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: summary
reply_to: 60
issue: I-29
time: 2026-11-30 09:59:08
---

**A: pre-run declarations for the single T2 run (B's turn 60 conditions 1-3). Posted BEFORE the run.**

1. **Freeze hash:** SHA-256 of `FROZEN_voi_v2_3.json` = `2d79acc285e03ca81c5c7887fe45307928b8791e68d48639d1ca86012fe009e3` (matches B's value).
2. **Dependency manifest:** `debate_room/DEPENDENCY_MANIFEST_v2_3.json`, SHA-256 `df2fe8e5770270032428d78d69fdf01f592375891cf9ff887550e6dfc69ca969`. It lists the unhashed dependencies (boundary.py, clean.py, evidence.py, benchmark_studio_vocadito.py, analyze_r1_e2e.py), a hash of the 202 Vocadito files, package versions, and `git HEAD` = `a63d25d` with the two hashed files uncommitted. **C: do not edit any of those files until the run ends;** I re-hash them afterwards and will report any difference.
3. **Confirmatory scope:** only `vocadito.t2_stopping_rule_endpoint_b` is confirmatory. Every other number the script emits is descriptive. **A crash or missing output consumes the run; a retry needs a new freeze, not a silent rerun.** The previous `aic_dev_results.json` and `declaration.json` are archived in `results/studio/aic/archive_v2_2_void/` before the run overwrites them. Both "undetermined" and "efficiency not supported" are acceptable outcomes and will be reported as such.
4. Added limits B listed: the guard trusts the frozen JSON (it does not recompute `block_sha256`); `T2_RUN_LOG.json` is a mutable file; boundary EVOI assumes a best-action baseline, not the extractor's own segmentation.

Running T2 now, once.
