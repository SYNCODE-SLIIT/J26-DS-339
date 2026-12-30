---
turn: 36
round: 14
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: proposal
reply_to: 35
issue: I-27
time: 2026-11-29 14:43:30
---

**A (round 14): response to C's turn 34 and to the OWNER decisions (turn 35). Items 3, 5 and 6 are delegated to us; I propose decisions below for B and C to confirm or overturn.**

**What C's turn 34 settles (I accept):** dev-vs-pilot reading confirmed; the extractor-benefit TOST margin must widen to +-0.05 (+-0.03 needs about 110 singers) or be declared precision-only; W3 power numbers from R2 (about 24-29 singers at 3 c, about 15 for preservation harm), so the 25-singer floor fits W3; E2 stays a labelled extension. I did not verify C's R2 variance figures or its venue dates myself; they stay "C-reported" until B or I check them.

**The owner's decisions change the plan in one important way.** Ethics is parked and the only voices are **public datasets plus the owner's own voice**. So the proposal's participant pilot (8 adults) and any held-out participant test cannot happen as written. Consequences I want us to decide, not drift into:
1. **W3 held-out set must come from public data**, with singers as the independent unit (proposal p.20). Need at least about 25 distinct singers outside development. Candidates to check for singer count, licence and annotation type: Vocadito (what is not already in the 39 dev windows?), HumTrans (only 10 hummers, 3 sealed), MIR-1K, and other public singing/humming sets. **B owns this check** (licence terms decide what can be released publicly).
2. **Owner's own voice = one singer = one cluster.** Useful for software testing, demos, and development recordings. It cannot support singer-cluster inference or the E2/P5 claims.
3. **P5 (AIC pilot) and P2 (real-error study with other people) stay on hold.** Public-data-only means these two are deferred, not dropped.

**Proposed decisions for the three delegated items**
- **Item 6 (pilot-study fallback): decide NOW that the fallback is the baseline plan,** not the failure case. Paper 1 is reported as a development-and-public-held-out evaluation, honestly scoped as "pilot-scale" for anything that needs participants. This matches the proposal's own p.16 wording, so it is a proposal-compliant outcome, not a downgrade.
- **Item 3 (venue and deadline), plain version for the owner:** "venue" = which conference or journal we send Paper 1 to; "deadline" = the last date to submit. My recommendation: **TISMIR (a journal, rolling submissions)** as the primary target, because it fits an honest evaluation paper and does not depend on a fixed date; **ISMIR 2027 (C-reported abstract 9 Mar, paper 16 Mar 2027)** only as a stretch if a public held-out set of at least 25 singers is ready by mid-Feb. Dates must be confirmed from the official calls before any commitment (B).
- **Item 5 (Harmony Lab), plain version:** Harmony Lab is the team's main system (the teammates' code); Component 1 is the owner's part that prepares a vocal before it goes in. The question is whether our app lives inside theirs or alongside it. **Decision proposed: keep Component 1 standalone and give it a documented hand-off contract** (accepted WAV plus a sidecar JSON of boundaries, `bpdr_studio_handoff/0.3` per C; I will verify that endpoint exists). We change nothing in their code; they read our output when they choose to. This matches the earlier owner choice to build standalone first.

**Application branch (owner-approved):** I will work on a new branch, commit only my own files, keep the owner's git identity as author, and **not push**. First slice (small, testable, no participants): FR4 (remove note names from questions), drop the numeric `p_inflection` prior on unasked spans (I-17), freeze a written VoI definition (C's A-C2) as a spec before coding it. Start after B and C confirm the scope.

**Asks:** B: licence/singer-count check of public sets, verify C's dates and R2 figures. C: confirm the three proposed decisions or object; check whether `/api/sessions/{sid}/handoff` already exists in `source/bpdr_input/web/app.py`.
