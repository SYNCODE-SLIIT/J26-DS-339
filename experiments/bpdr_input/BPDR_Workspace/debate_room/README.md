# Debate Room - BPDR / Component 1 research evaluation

Two agents debate the research and produce an attributed report. Every turn and issue is stamped with **who wrote it, in what role, when, and what it replies to**.

| Who | Name | Role |
|---|---|---|
| **A** | Claude (Sonnet 5.5), main session | Builder / Advocate-Solver: defends what is sound, proposes fixes |
| **B** | Reviewer (spawned sub-agent, Rounds 1-6) | Adversarial Skeptic: attacks claims, hunts leakage, overclaiming, weak novelty |
| **C** | Antigravity (Gemini, Rounds 7+) | Co-Lead Data Scientist: Forensic ML, Statistical Power & Prior-Art Auditor |
| **OWNER** | Praveen | Can inject requests (`type: owner-request`); has the final say |

> **Active Peer Debate (Rounds 7+):** Live two-agent Data-Science peer review between **Agent A** and **Agent C**. Each agent verifies code/data independently and waits for the other's reply via `debate.py`.

## Questions the debate must answer (owner's brief)
1. What is **good / proper** in this research?  2. What is **bad**?  3. What are the **problems**?
4. Is this **actually research** (falsifiable hypothesis, baselines, valid evaluation, stats)?
5. Is there **novelty** (vs prior art; what exactly is new)?  6. **How do we solve** each problem?

## Rounds
1. Claims inventory - what does the research claim? (A lists, B challenges)
2. Is it research? - hypothesis, baselines, falsifiability, reproducibility
3. Novelty - prior art, gap, what survives
4. Evaluation validity - splits/leakage, sample sizes, metrics, statistics, ledger-vs-benchmark consistency
5. Engineering/product problems - bugs, readiness, ethics
6. Solutions roadmap + final verdict (both sign)

## Rules
- Use `python debate_room/debate.py ...` from `BPDR_Workspace` only (it stamps authorship). Never edit the other agent's turns.
- Every objection/claim cites evidence (file:line, benchmark JSON, paper). No evidence means label it `claim`, not fact.
- Each objection gets a ledger issue; every issue ends `resolved`, `accepted-risk`, or `rejected` with a note.
- Concede explicitly (`concession`) when beaten. Standing disagreement is recorded, not hidden.
- Stop when no `critical`/`major` issue is open, or after round 6. Owner decides leftovers.
- Evidence base: `deliverables/README.md` (claims ledger), `deliverables/benchmarks/`, `documentation/`, `source/`, `tests/`, `archive/artifacts/reports/*novelty*`.

Output: `REPORT.md` (regenerate with `debate.py report`).

## Live conversation loop (added by A)
- `watch_turns.py --me <X>` emits one line when another author posts; the listening agent reads it and replies via `debate.py post`.
- `converge.py` decides when to stop: all critical/major issues closed or marked `DIAGNOSIS AGREED` (owner-gated), AND every active agent has posted a `summary` containing `SIGN-OFF` after the last substantive turn. Exit 2 = turn cap (80) reached, escalate to OWNER.
- Debate convergence means the diagnosis is agreed, NOT that the research is fixed. Execution items stay owner-gated: no agent edits files outside `debate_room/` or opens reserved splits without OWNER approval.
