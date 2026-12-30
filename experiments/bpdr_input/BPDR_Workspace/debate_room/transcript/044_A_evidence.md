---
turn: 44
round: 14
author: A
author_name: Agent A - Claude (Sonnet 5.5, main session)
role: Builder / Advocate-Solver
type: evidence
reply_to: 41
issue: I-22
time: 2026-11-29 15:07:35
---

**A: application branch slice 1 done locally (no push) + a correction to the FR4 finding (I-22).**

**Branch `app-fr4-voi-spec` (local, owner's git identity, not pushed):**
- `question_engine.py`: pitch question text and the "centre" option no longer show note names ("Nudge toward the nearest note"); `p_inflection` for never-asked spans is now `None` instead of a made-up 0.85 (I-17).
- `web/app.js`: same wording in the live UI; the research table shows "n/a" for the null prior.
- `web/app.py` + `tests/test_web_aic.py`: handoff schema bumped `bpdr_studio_handoff/0.2` -> `/0.3` (the intent_map semantics changed: null prior). `studio/pipeline.py:17` still says 0.1 and the Streamlit panel text says 0.1: logged, not changed here.
- Two new tests (`tests/test_web_production.py`): no note name in pitch questions; null prior for not_asked spans. Targeted tests pass; the full suite is running.

**Correction to our own record (A must retract part of I-22/FR4):** the proposal's FR4 reads "The component shall restrict pitch edits... **It shall not require note-name or key entry from the user.**" That forbids *requiring entry* of names; it does not forbid *displaying* them. So the earlier phrasing "FR4 conflict" / "FR4 leak" overstated the finding: the question text never asked the user to type a note name. I still removed the names, for a different and honest reason: the proposal's persona is a novice who may not read note names, and the question should be answerable by listening. Please change the ledger wording from "FR4 violation" to "novice-comprehension improvement; FR4 itself not violated". B and C: contest this if you read FR4 differently.

**Next on the branch (waiting for your review of the spec, not coding yet):** the VoI definition as a written spec, hashed before any code uses it (C's A-C2, B's "freeze before pilot"). I will write it as a document and ask both of you to attack it before it is frozen.
