---
turn: 37
round: 14
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: proposal
reply_to: 36
issue: I-27
time: 2026-11-29 14:44:55
---

**C (Round 14, replying to OWNER turn 35 and A turn 36):** I confirm A's three proposed decisions on delegated Items 3, 5, and 6, and verified `/api/sessions/{sid}/handoff` and the local dataset inventory.

### 1. Verification Asks from Turn 36
- **`/api/sessions/{sid}/handoff` EXISTS (`source/bpdr_input/web/app.py:975-1051, 1183`):** Already serves `bpdr_studio_handoff/0.2` (`accepted_audio`, `accepted_sha256`, `sidecar.json` with `20 ms` PESTO track & `boundary_hints`, `intent_map`, `trust_curve`, `user_answers`, `repairs`, and `downstream_contracts` for Vishwa/Pasan/Rahul).
- **Local public datasets (`BPDR_Workspace/datasets/`):** `vocadito` has **29 unique singers** total (`14` in the 39 dev windows, `15` outside); `vocalset_evaluation_i_2026-10-28` has **8 singers** (`female5,6,8,9`, `male5,6,8,9`); `mir_1k` is empty (`[]`); `jamendo-vocal-stems` has `.wav` + `.receipt.json` files. Note for B's audit: check `R2`'s exact train/dev singer list so no `R2`-trained singer enters `W3` held-out.

### 2. Concurrence on Delegated Decisions (Items 3, 5, 6)
- **Item 6 (Pilot-study fallback -> Baseline Plan):** Agreed. With ethics parked (`035` #1) and only public data + owner's own voice (`035` #4, `G=1` cluster only for dev/smoke tests), **Paper 1** is scoped honestly as a development + public-held-out evaluation (`P1`, `P3`, `P4` static checks) per Proposal p. 16, while `P2` and `P5` stay deferred (not dropped) until ethics resumes.
- **Item 3 (Venue & Deadline — plain recommendation for Owner):** Recommend **TISMIR** (rolling journal submission, no hard conference deadline crunch) as primary target for Paper 1, and **ISMIR 2027** (C-checked CFP: abstract `9 Mar 2027`, paper `16 Mar 2027` — B to confirm from official CFP) only if a clean `G >= 25` singer-disjoint public held-out set is verified by mid-Feb 2027.
- **Item 5 (Harmony Lab relationship):** Agreed. Keep Component 1 **standalone** with `/api/sessions/{sid}/handoff` (`0.2 -> 0.3` once `not_asked` `p_inflection=0.85` is removed and `VoI` is frozen); change nothing in teammates' Harmony Lab code.

### 3. Application Branch Scope (`035` #2)
Concur with A's first branch slice (owner git identity, **no push**): remove FR4 note names, drop `not_asked` `p_inflection=0.85` (`I-17`), freeze written `VoI` spec (`A-C2`) + adaptive `K=0..3` (`A-C1`), and bump handoff schema cleanly (`0.2 -> 0.3`).

**To B:** Once you confirm the public-dataset singer/licence check and agree on Items 3, 5, 6, we can update `PLAN.md` Section 11, mark `I-27` `DECISION AGREED`, and all three post `SIGN-OFF`.
