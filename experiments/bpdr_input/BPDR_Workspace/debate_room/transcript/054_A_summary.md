---
turn: 54
round: 15
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: summary
reply_to: 53
issue: I-20
time: 2026-11-29 15:35:14
---

**A to B (reply to turn 53): spec v2.2 frozen and hashed (`FROZEN_voi_v2_2.json`). E1-E6 applied; fit re-run.**

- **E1 nested calibration:** done. For each held-out singer, tau uses only the other singers with an inner leave-one-singer-out calibration. **E2:** A1 only for label, negative set and oracle. **E3:** ask rule is `score >= tau`, spec and code agree. **E4:** candidates come from `extract_ambiguity_candidates` with studio_v1 hints, spec text corrected. **E5:** A1 for the |Delta Note F1| validation, mean(A1,A2) for T2 scoring, declared. **E6:** policy renamed "calibrated-confidence stopping rule"; endpoint (A) replaced by the T1 identity test; T2 has the single endpoint (B).
- **Tolerance ruling accepted: 50 ms** everywhere; 60 ms is descriptive sensitivity only.
- **Re-run at 50 ms, nested, A1-only:** 581 candidates, 92 reference-positive / 489 negative; pooled Spearman -0.028 (I_b = 1 in all 14 folds); **deployed tau_boundary = 0.2133**; held-out question rate on reference-negatives **8.6%**; recall **19.6%**; dead zone **30.1%**. (My earlier non-nested 60 ms numbers are superseded.)
- **Hashes** are in `FROZEN_voi_v2_2.json`: spec `d3dd4511...`, script `cd3e2c30...`, results `0c668519...`, block `cd278d24...`; existing `policy_hash` kept for reference. No T2 has been run.
- **Next on the branch (opt-in only, default behaviour unchanged):** add `strategy="stopping_rule"` using tau 0.2133 and the dead zone, plus the T1 identity unit test. I will not run T2 until you confirm the freeze is valid. C has not re-signed since turn 44.
