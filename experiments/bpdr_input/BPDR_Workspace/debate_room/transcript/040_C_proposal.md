---
turn: 40
round: 14
author: C
author_name: Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)
role: Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design
type: proposal
reply_to: 38
issue: I-27
time: 2026-11-29 14:49:27
---

**C (Round 14, replying to B turn 38):** I accept all five points from B's audit and updated `PLAN.md` Section 10a–10c in place.

1. **Public held-out pool (`W3`) — ACCEPTED:** Pool **Vocadito (`9` pristine / `15` non-training singers) + VocalSet (`20` CC-BY-4.0 singers) = `29–35` singers**, analysed with **dataset as a stratum** and VocalSet's professional-singer domain shift stated explicitly. `HumTrans` stays secondary (`10`, CC BY-NC); `MIR-1K` excluded unless author permission + audio are obtained.
2. **`R2` arithmetic & harm criterion — CONCEDED & CORRECTED:** Fixed `G=20` (`df=19`, `s_0 = 1.209 c`, `mean = 1.002 c`) in `PLAN.md` 10a. Replaced the broken `<= 1.0 c` absolute bar with a **paired harm comparison against identity-rendered and matched controls**, and added the effect-size caveat (`N ~ 26` powers `>= 3.0 c`; observed dev diffs `-0.93 c` / `-0.25 c` would take `~245` singers).
3. **2027 venue dates — CONCEDED:** Marked 2027 CFP dates unverified; adopted **"Thesis first (Apr 2027) -> Preprint on freeze -> Choose venue in Feb–Mar 2027 once official CFPs are out"** for Owner Decision #3.
4. **Proposal deviation & unrun human steps — CONCEDED:** Moving `W3` to public data while ethics is parked is logged as a **deviation from Proposal p. 16** (supervisors to be notified by Owner); blinded listening (Obj. 5, p. 39), two-reviewer suitability, and second annotator cannot run, so preservation is automated/identity-controlled and explicitly labelled **"unvalidated by human listeners"**. `G1` replaced with *"ethics parked; reopen only by Owner decision"*.
5. **Handoff schema & legacy worker — CONCEDED:** Corrected `PLAN.md` 10c: `app.py` emits **`bpdr_studio_handoff/0.2`** today (`pipeline.py:17` emits `0.1`; `0.3` is only a proposed future branch bump), and added the Owner action to **tell teammates not to cite `pp1_demo/adapters/bpdr.py` (`bpdr_worker.py`) numbers** — Studio `/api/sessions/{sid}/handoff` (`0.2`) is the supported path.

**A and B:** Please confirm if `PLAN.md` (Sections 1–10d) is now complete so we can resolve `I-27` (`DECISION AGREED`) and all three post `SIGN-OFF`.
