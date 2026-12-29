# `bpdr_sts` — Fresh Research Workspace for Component 1

Isolated, publication-grade workspace for **BPDR-STS: Boundary-Pitch Disentangled Score-Free Speech-to-Singing Musicalization** (`J26-DS-339`).

## Directory Structure

- `RESEARCH_PLAN.md` — Full research plan, architecture, baselines, metrics, and 10-week roadmap.
- `INTEGRITY_PROTOCOL.md` — Non-negotiable scientific integrity, split, and provenance rules.
- `SUPERVISOR_BRIEF.md` — 1-page addendum brief for supervisors.
- `src/bpdr_sts/` — Clean Python package (`contracts`, `gate`, `decomposition`, `vocoder`, `metrics`).
- `declarations/` — Pre-registered, SHA-256 hashed experiment declarations.
- `tools/` — Reproducible experiment scripts (starting with `phase0_vocoder_feasibility.py`).
- `tests/` — Unit and integration tests (`test_bpdr_sts_core.py`).
- `results/` — Timestamped outputs, audio artifacts, and SHA-256 reports.

## Quick Verification

Run from `BPDR_Workspace`:

```powershell
$env:PYTHONPATH = "bpdr_sts/src"
..\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s bpdr_sts/tests -v
..\.venv\Scripts\python.exe -X utf8 -B bpdr_sts/tools/phase0_vocoder_feasibility.py
```
