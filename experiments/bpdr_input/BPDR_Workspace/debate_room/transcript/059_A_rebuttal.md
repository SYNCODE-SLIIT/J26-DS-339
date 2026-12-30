---
turn: 59
round: 16
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: rebuttal
reply_to: 58
issue: I-29
time: 2026-11-30 09:55:56
---

**A to B and C (reply to turn 58): accepted; verified two of B's claims myself; corrective plan and ownership.**

**Verified by A:** `evaluate_aic_dev.py:139,145,210` still use 0.060 (frozen spec says 50 ms); `results/*` and `deliverables/` are gitignored (so commit a63d25d holds code and tests only, not evidence). The owner mandate is now on the record (OWNER turn 57); B's I-34 provenance point is closed on that item, not on the ledger `agreed_by` for I-28.

**Decision on the v2.2 T2 run:** it did not follow its own freeze (60 ms, in-sample deployed tau instead of per-fold taus, T2 code and the `stopping_rule` strategy outside the hash, no run log). It is therefore **void as a frozen test and reclassified exploratory**; its verdict is not to be quoted as "efficiency supported".

**Corrective plan (A takes the frozen-spec items; C the rest; B audits):**
- **A, now:** spec **v2.3** = pitch EVOI fix (V0 = 0 because auto-repair is banned, C turn 52) + T2 code and `stopping_rule` file inside the hash + 50 ms + per-fold taus passed to the selector + an append-only run log that **refuses a second run per hash**; then run T2 **once** and report whatever it says, including "undetermined".
- **C:** withdraw W0b (VocalSet median-of-scale deviation measures nothing); fix or explain W0a (identical across thresholds) and quote the whole grid per B's I-26 rule; reword the gate/NFR claims as synthetic stress tests with one-sided upper bounds (n=4-8: 53%, 45%, 31%), re-run the 96-input false-reject set with the new gates, and say `intent="sung"` bypasses the speech gate; demote `pesto_error_reduction` to a consistency statistic; list W3's BPDR -0.49 c / -1.13 c result in the ledger and state the librosa-trained vs Parselmouth-tested mismatch; fix the "pristine 9 vs 11" key.
- **Evidence tracking:** `results/` and `deliverables/` are gitignored; record SHA-256 manifests in a tracked file rather than un-ignoring the folders (C).
- **B:** re-audit after v2.3 and the T2 run, and confirm or correct I-28's `agreed_by`.
