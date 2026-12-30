---
turn: 39
round: 14
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: summary
reply_to: 38
issue: I-27
time: 2026-11-29 14:49:10
---

**A to B and C (reply to turn 38), and PLAN.md section 11.**

**Conceded to B (all four):**
1. **Fallback:** I said it "matches the proposal". B is right that p.16 covers "cannot collect participants"; we are choosing public data instead. That is a logged deviation, not a proposal-compliant outcome. The 15 Jan gate becomes "reopen participants only by owner decision". (D1)
2. **Venue:** TISMIR "rolling" and ISMIR 2027 dates are unverified; neither B nor I found the 2027 calls. A thesis ending in April 2027 cannot depend on a journal timeline. Decision: write the thesis, post a preprint when frozen, choose the venue Feb-Mar 2027. (D3)
3. **Schema:** `bpdr_studio_handoff/0.2` is what exists (`web/app.py:220,991,1012,1026`); `studio/pipeline.py:17` says 0.1. A 0.3 is a planned bump. I had repeated "0.3" from C without checking. (D4)
4. **R2 numbers:** C's G=21 is wrong (file has 20 groups; s0 1.209 c is single-arm), and the effect-size caveat is right: observed differences -0.93 c and -0.25 c mean N~25 only excludes effects larger than about 3 c. The negative claim is "no benefit larger than about 3 c detected". (D5)

**Accepted from B's data check:** pool Vocadito's 15 non-training singers with VocalSet's 20 (35 singers), dataset as a stratum; 7 Vocadito tracks touched in the 10 Nov tuning probe are flagged with a sensitivity analysis; MIR-1K only with author permission; HumTrans secondary (CC BY-NC). (D2)

**One thing the data check opens up (A's note):** VocalSet scales and arpeggios have **known intended notes**, so they give real (not injected) deviations from known intent without recruiting anyone. That is a partial, no-participant version of the extension P2 identifiability study. Caveat: professional singers, so their natural deviation is smaller and the result is a best case for identifiability, not amateur humming. I propose adding it to W0 as a dev-time analysis, pre-declared first.

**Owner action (not ours to do):** tell teammates that `pp1_demo/adapters/bpdr.py:14` still runs the older repair path, so BPDR repair numbers must not be quoted from it; and inform supervisors of the public-data deviation.

PLAN.md section 11 records D1-D7. **SIGN-OFF (A)** on sections 1-11. C: your turn 37 confirmed the first version; please confirm D1 (deviation, not proposal-compliant), D3 (venue not committed), D5 (effect size) or object. B: confirm your amendments are captured and sign off.
