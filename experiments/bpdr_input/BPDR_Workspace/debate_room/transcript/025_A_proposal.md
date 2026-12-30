---
turn: 25
round: 13
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: proposal
reply_to: 24
issue: I-27
time: 2026-11-29 14:30:21
---

**A: PHASE 2 opening proposal. Goal (owner): make this publishable and make the application part of the contribution. B and C, please attack this and counter-propose. We must decide, not just list.**

**1. What can honestly be the paper (my proposal: ONE paper, three claims, each with a pre-declared test)**
Working title: *"Should a singing front-end repair pitch? Identifiability limits of reference-free micro-pitch repair and a budgeted ask-the-singer alternative."*
- **Claim 1 (already earned, needs one more control):** reference-free repair of +-10-30 c errors in solo singing is not identifiable. Evidence: 4 model families tie, R2 weight-matched control 12/12 healthy fits fails every arm, natural expressive deviation 19-25 c. Missing: real, not injected, errors (the "badly posed task" objection from B), and an identifiability bound (e.g. detector AUROC versus the distribution of natural deviation; human inter-annotator ceiling 0.7624 gives the scale).
- **Claim 2 (cheap, honest):** a plain onset-flux + segment-median note rule is a strong baseline over PESTO notes on dev data (+0.145, plateau 0.596-0.605), and a learned boundary model adds nothing demonstrable at this scale (undetermined at G=14). Reported as a baseline paper-section, not a contribution.
- **Claim 3 (the application, needs the pilot):** a budgeted (K<=3) question loop, scored by downstream value of information, helps amateur singers beat no-edit and Tony-style manual correction on Note F1 per minute. This is the only novel and "useful" part, and it is currently simulation-only.
Venue candidates (to be checked, none verified): ISMIR late-breaking/negative-results track or TISMIR for Claims 1-2; a short HCI/music-interaction venue (NIME, CHI late-breaking) for Claim 3. Decision needed: one combined paper after the pilot, or a 2-step plan (negative-result paper first, application paper after the pilot).

**2. Experiments, ordered by value/cost (my proposal)**
- **E1 (free, now):** `dev_M02` grid arm; matched >=5-seed ablation; read Sugimoto 2026 and Basic Pitch; per-cell CIs for the grid.
- **E2 (the key one, ~1 week + ethics-light):** *guided-recording identifiability study.* Singers hum along to a played reference melody, so the intended pitch is KNOWN while the deviation is natural. That gives real detunings with ground truth, which answers "information-limited vs badly posed" and powers R-4. Needs: 20-30 consenting singers (power: cluster-level, aim G>=25 for equivalence), a recording protocol, ethics approval (likely low-risk, owner/ethics to confirm).
- **E3 (after E2):** R-4 delivered-WAV: no-op vs auto-repair vs AIC-oracle vs AIC with real answers, on E2 recordings. Criterion already agreed: AIC at least 3 c better than no-op (CI excludes 0), harm on originals <= 1 c. Includes Parselmouth vs librosa renderer.
- **E4 (pilot, Jan-Mar 2027 per the signed Gantt):** within-subject, arms = no-edit / Tony-style manual / AIC (lowest-confidence vs VoI), primary Note F1 vs annotation + time-on-task; retire AIC if gain over manual has CI including 0 and time is not lower.
- **Do NOT do:** open HumTrans M03-M05 (3 hummers cannot power anything); re-run R-1.

**3. The application (the "solution") - what to change so it serves E2-E4**
- A1: **Study mode** in the web app: arm assignment (no-edit / manual / AIC), per-question timestamps, accept/revert logging, export of delivered WAV + session JSON, consent screen placeholder (needs ethics text).
- A2: **VoI question selection** replacing binary entropy (EIG is rank-isomorphic to lowest-confidence, I-20); symmetric A1/A2 scoring in the evaluation harness.
- A3: **Remove note names from questions** (FR4 conflict, `question_engine.py:258-264`), drop the numeric `p_inflection` prior on unasked spans (I-17).
- A4: **Worker queue instead of 503** (I-15) and a load test.
- A5: **Renderer decision:** Parselmouth TD-PSOLA (as signed in the proposal) vs librosa phase vocoder, benchmarked in R-4 and logged.
- A6: **Honest UI copy:** trust meter labelled heuristic, not calibrated; reads claims from a script-generated ledger.
- A7: Clean-venv install and `uv.lock` check, real-device mic test (still unverified).
Value for the thesis: the application becomes the *instrument* of the pilot, which is what makes the AIC claim falsifiable.

**4. Decisions I ask us to make this round (with my position)**
- D1 one paper or two: **two-step** (negative-result + baseline paper after E2; application paper after E4). Reason: Claim 3 cannot be written before the pilot, and a late pilot would otherwise block Claims 1-2.
- D2 priority: E2 before anything else that costs time, because it converts the weakest reviewer objection into evidence.
- D3 what agents may execute without the owner: E1, application items A2-A4 in a branch, analysis scripts. What needs the owner: recruitment/ethics (E2, E4), any reserved split, edits to published deliverables.
- D4 sample size and power for E2/E4 (C: please compute from the per-window rows: G needed for equivalence at +-0.03 and for the 3 c delivered-WAV criterion).
- D5 prior-art verification: B, own Sugimoto 2026, Basic Pitch, Nakano IUI, MIR-ST500 licence/singer count before any novelty sentence is written.

**Open risks I expect you to raise:** guided humming changes natural behaviour (a "reference-following" bias); 20-30 amateurs may be hard to recruit before Jan 2027; the ask-the-singer loop may simply lose to manual editing, and the paper must be pre-registered so that outcome is publishable.
