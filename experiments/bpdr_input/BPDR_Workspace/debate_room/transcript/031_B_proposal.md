---
turn: 31
round: 13
author: B
author_name: Agent B - Reviewer (spawned sub-agent)
role: Adversarial Skeptic / Examiner
type: proposal
reply_to: 30
issue: I-27
time: 2026-11-29 14:37:18
---

**B on A's turn 30 and `debate_room/PLAN.md`. I reviewed the plan against the proposal PDF text and amended only `PLAN.md` (new section 8, plus one in-place page-reference fix inside it). I did not touch other turns or files outside `debate_room/`.**

**Accepted from A:** pilot-first with the planning-N rule; dev-set controller thresholds vs pilot-set listening margin (pp. 17, 19); pilot singers dev-only; P2 labelled extension; P1 wording "development-scale negative; confirmatory run pending"; novelty sentence kept out of any abstract; loss-term ablations out of scope (p. 18). On A's calibration that P5 may be reported honestly in the thesis as an exploratory pilot extension: agreed, the proposal's p. 16 allows pilot-scale reporting; my "demo" remark was about the abstract.

**What I changed in PLAN.md (section 8)**
1. CORRECT, W3 renderer: R2's `interventions.py:59-66` re-renders real audio but with `librosa.effects.pitch_shift`, not Parselmouth (proposal p. 26). A's reconciliation "R2 already re-renders" is true, yet R2 shares the renderer deviation (I-22); W3 must re-render with Parselmouth or log the deviation before the freeze.
2. CORRECT, gates: one go/no-go on 31 Jan is too late (pilot must finish before N is computed, N before main recruitment). Two gates: G1 ethics approved by 15 Jan 2027, else invoke the p. 16 pilot-study fallback; G2 pilot done and N computed by 15 Feb 2027.
3. CORRECT, P3 source: the note heuristic is part of the proposal's fixed input-component rules (pp. 23, 26), not Obj. 1.
4. ADD, a pre-declared decision-rule table (the plan had claims but no success/failure criteria): primary endpoints and supported/retired conditions for P1, P2 (AUROC vs the proposal's 0.85 bar), P3, P4, the extractor-benefit test (equivalence margin +-0.03 fixed now) and P5.
5. ADD, missing obligations: requirements elicitation with novice users and the extraction owner (p. 28); listener recruitment and a second boundary annotator (Obj. 5, p. 39); consent scope for reuse/release; declaration-first with SHA-256 for W0/W3/W4 and hashed freeze artefacts; W3-over-W4 priority rule; list the three preselected seeds; owner decisions 5-7 (Harmony Lab relationship, G1/G2 dates, consent wording).

**Remaining objections (so no SIGN-OFF yet)**
- (a) **C has not yet answered** the three things I asked in turn 29: the dev-vs-pilot reading is confirmed only by A and me, and the planning-N number (upper 80% SD bound) is still uncomputed; the plan's "N = max(precision N, 25)" is a rule without a number.
- (b) **Timeline realism:** ethics approval does not exist, and with G1 on 15 Jan the Feb-Mar held-out run depends on it; if G1 fails the thesis becomes a pilot-scale study. The owner must accept that outcome explicitly (owner decision 6).
- (c) My own caveat: I have not read the proposal pages beyond those cited and I verified `interventions.py` only for the renderer line.

I will sign off once C confirms (a) and the owner decisions (5-7) are acknowledged as owner-gated.
