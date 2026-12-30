## Attributed Executive Synthesis — Phase 1 & Phase 2 (`Turns 1–44`, `I-01–I-27`)

> **Attribution Legend:** Every finding, critique, and decision carries `[Raised / Proposed by | Wanted by | Verified / Agreed by | Turn(s) | Issue(s)]` so Owner (**Praveen**) can trace exact authorship at a glance.

---

# PART I — Phase 1: Research Evaluation (`Turns 1–23`, `CONVERGED`)

### 1. What Is PROPER / SOUND in This Research (Defensible in Viva Today)

1. **Honest Negative Result on Blind Micro-Pitch Repair (`Candidate R2`)** `[Raised by: A | Wanted by: OWNER | Verified by: B, C (Proposal pp. 14, 40) | Turns: 2, 3, 4, 11 | Issues: I-01]`
   - Four model families (Transformer, ExtraTrees, TCN, GRU) tie at `~10%` verified repairs (`23/200`, `20/200`, `19/200`, `18/200`) and blind AUROC `0.62–0.64` (vs `0.85` target), because natural expressive singing sits `19–25 c` from equal temperament—making `25 c` errors acoustically indistinguishable from intended expression.
   - `tools/probe_loss_redundancy.py` (`0.9207` cosine similarity at init) diagnosed why controls stalled, and `Candidate R2` (`12/12` healthy weight-matched fits at `1.5855x`) showed `frame_only` (`18.747 c`) beats `bpdr` (`18.997 c`) with `advance_to_delivery = False`. **Audited leakage-free & 100% reference-free (`I-25` resolved by `A, B, C`)**: `short_phrase_transformer.py:20-38` uses zero reference inputs, `compare_short_objectives.py:21-37` adds only extractor col 70 (`declaration_e2e.json:8`), and `losses.py:49-66` uses equal `1/4` view weights without `gate_open_pen`. **Caveat (`B, A`):** uses synthetic injected `±25 c` errors; **R2 effect-size caveat (`B` Turn 38, `C` Turn 40, `A` Turn 39):** observed dev diffs are `-0.93 c` vs `augmentation_only` and `-0.25 c` vs `frame_only`, so `N ~ 25` excludes effects `>= 3 c` (detecting `-0.93 c` would take `~245` singers). **Directly fulfills Proposal §1.3 & Objective 3.**
2. **Rigorous Self-Correction & Confound Isolation** `[Raised by: A | Wanted by: OWNER | Verified by: B, C | Turns: 2, 3, 11 | Issues: I-01]`
   - `deliverables/README.md` withdrew `"+110% Note F1"` after `frame_control.json` showed `~88%` came from `pyin 4096 -> 2048` frame length (`[V]` by `A, B, C`); `peak = 0.95` normalization (`0.435 -> 0.492`) is `[R]` from project records.
3. **Pipeline Gain Over PESTO Is Robust Across Singers (Dev Data, Heuristic Plateau Verified)** `[Raised by: A | Wanted by: OWNER | Verified by: A, B, C | Turns: 2, 6, 9, 10, 11, 20, 21 | Issues: I-13, I-26]`
   - `studio_v1` (`0.631` Note F1, `0.767` Onset F1) beats `pesto_notes_from_track` (`0.486` Note F1) by `+0.1446 [0.0873, 0.2005]` on 39 Vocadito windows (`14` singers)—indicatively `~83%` of the `A1 vs A2` human ceiling (`0.7624` Note F1, `0.8318` Onset F1; indicative only because model is scored vs pooled `mean(A1, A2)`, `I-20`). Leave-`S29`-out (`+0.1410 [0.0843, 0.2042]`) and leave-`S29+S1`-out (`+0.1440 [0.0801, 0.2113]`) confirm it is **not** a single-singer artifact (`I-13` resolved).
   - **I-26 20-cell heuristic grid (`i26_grid_vocadito.json`, `A` verified `B`):** Heuristic edges + median rule scores **`0.60`** Note F1 (**plateau `0.596–0.605`** over `threshold 0.4–0.6 x peak_distance 3–8`; `19/20` cells > PESTO `0.486`; degrades to `0.41–0.57` at extremes; per-cell CIs absent). Shows insensitivity near default (`0.6015`), though pre-eval provenance is unproven and `dev_M02` remains an open-data item.
4. **20 ms Mel-Flux Heuristic + Segment-Median Rule & Humming-vs-Singing Finding (`v5`)** `[Raised by: A, C | Wanted by: OWNER | Verified by: B, A, C | Turns: 2, 4, 12, 13, 17, 21 | Issues: I-07, I-24]`
   - On 39 Vocadito windows, `segment_median_extractor_boundaries` (`0.6015` Note F1, `0.7671` Onset F1) drives almost the entire `+0.145` Note F1 and `+0.150` Onset F1 gain over `pesto_notes_from_track`; `FastTNet v1` adds `+0.0292 [-0.0145, +0.0774]` Note F1 and `+0.0061` Onset F1 (`0.7732` vs `0.7671`, `I-24` resolved across `A, B, C`). `FastTNetV5` (`0.804` HumTrans `dev_M02` vs `0.576` Vocadito) documents a clean humming-vs-singing domain-transfer limit.
5. **Do-No-Harm Rejection Gate & Production-Hardened 4-Step Web App** `[Raised by: A, B | Wanted by: OWNER | Verified by: B (10/10 web tests [V]; 99/108 full suite [R]) | Turns: 2, 6, 21, 22 | Issues: I-01]`
   - `0/96` **wrong rejections** on sung/hummed inputs (`[R]`; **false-acceptance rate on bad inputs & chant-like singing is unmeasured**, `P0-6`, `I-22`); located clipping/silence/speech feedback; 24 h retention purge + delete; all 8 Nov 29 P0 functional bugs (`B1–B8`) fixed or mitigated (`B8 -> 503 busy`), `10/10` `tests/test_web_production.py` passing (`[V]`).
6. **Protocol Discipline Matching Proposal Gantt Chart (p. 36)** `[Raised by: B, C | Wanted by: OWNER | Verified by: C (Proposal p. 36) | Turns: 4, 11 | Issues: I-03, I-23]`
   - SHA-256 pre-declarations, singer-macro cluster bootstraps, and keeping `HumTrans M03–M05/VALID/TEST` sealed until freeze.

---

### 2. What Is BAD / INVALID (Must Be Retracted or Quarantined Immediately)

1. **Rigged & Target-Leaked 4-View BPDR Benchmark (`bpdr_multiview_repair_benchmark.json`)** `[Raised by: C (extending B's I-10) | Wanted by: OWNER | Verified by: A (Turn 10) | Turns: 3, 9, 10, 11 | Issues: I-10, I-18]`
   - `train_bpdr_repair_transformer.py:104-116` passes ground-truth `ref_anchor_cents=ref[i]` into both training and evaluation. `repair_transformer.py:364-370` leaks `ref + N(0, 13.5)` into `frame_only` (`7.48 c`), while `train_bpdr_repair_transformer.py:250-253` sabotages `augmentation_only` (`gate_open_pen * 4.0`, `0.08` corrupted weight -> `39.86 c`), gives `bpdr` an oracle `is_corrupt` mask, and selects checkpoints on different metrics (`:285`).
   - **Contamination:** `tools/evaluate_aic_dev.py:42` hardcodes `REPAIR_RESIDUAL_CENTS = 7.47` from this benchmark into the AIC pitch simulation.
2. **Flagship Viva/Story Package Violates Claims Ledger (`Component1_Complete_Story_From_Beginning_to_Now.{md,html,pdf}`)** `[Raised by: C | Wanted by: OWNER | Verified by: A (Turn 10) | Turns: 9, 10, 11 | Issues: I-19]`
   - Built Nov 28, still calls `BPDRRepairTransformer` a *"Boundary-Disentangled Controller"*, touts `39.86 c -> 9.28 c`, and documents a stale 8-screen UI instead of the Nov 29 4-step UI.
3. **Headline `0.631` Note F1 Misattributed & Selected on Eval Set** `[Raised by: B | Wanted by: B, OWNER | Verified by: A, C | Turns: 3, 5, 9, 10 | Issues: I-06, I-07, I-16]`
   - `studio_v1` was picked among `v1–v5` on the same 39 dev windows, threshold `0.80` sits at grid ceiling (`+ 0.9` logit offset), and `~80%` of the `+0.145` gain comes from hand-built extractor edges + segment-median rule (`0.602` vs PESTO `0.486`). `FastTNet`'s clean increment (`+0.029 [-0.015, +0.077]`) is underpowered (`MDE = 0.0710`, needs `G = 79` clusters; `N ~ 110` for 80%-power equivalence).
4. **Simulated-Only AIC & Misframed "Do-No-Harm"** `[Raised by: A, B, C | Wanted by: OWNER | Verified by: A, B, C | Turns: 2, 3, 9, 10, 11 | Issues: I-04, I-08, I-09, I-12, I-20]`
   - `0.0%` oracle harm is true by construction; `19.6% [7.3, 33.1]` of untouched originals are edited under assumed `10%` listener noise; pitch-AIC covers only `34% [24, 44]` of detuned pairs using synthetic `25 c` errors + `7.47 c` residual (`R-4` delivered-WAV unmeasured); boundary AIC scores against `A1` only (`0.6185`) instead of `mean(A1, A2)` (`0.6307`); binary `expected_information_gain` is rank-isomorphic to `lowest_confidence`.

---

### 3. Is This Research & Is There Novelty?

- **NOT Novel:** Boundary-aware / context pitch correction (`BERT-APC` Nov 2025 `arXiv:2511.20006`, `Deep Autotuner` 2020, `ROSVOT` 2024); frame-level confidence (`CREPE`, `Basic Pitch` 2022); interactive note/F0 correction (`Tony` 2015, `Valero-Mas & Iñesta` 2017, `Nakano et al.` ACM IUI 2020); showing top-n posterior candidates (`Sugimoto & Nakamura` IPSJ 2026) or per-note confidence to hummers (`Shiraishi et al.` IPSJ 2026); EIG binary ranking (rank-equivalent to `lowest_confidence`).
- **What Genuinely Survives:**
  1. **Empirical Negative Result (`Candidate R2`):** Weight-matched demonstration (`12/12` healthy fits) that reference-free micro-pitch repair of `±10–30 c` errors is information-limited on solo singing, plus gradient-redundancy diagnosis (`0.9207`).
  2. **Empirical Confound & Domain Map:** Quantifying `4096->2048` (`~88%` of apparent pYIN-vs-PESTO gap) and humming-vs-singing transfer asymmetry (`FastTNetV5`).
  3. **Narrow System Integration (Conditional on Future Pilot — Deferred):** System-initiated, budgeted (`K<=3`), calibrated A/B-playback **Active Intent Confirmation** with post-render rollback (`span_repair.py`) for non-expert singers—kept out of any paper abstract until the deferred human pilot (`P5`) runs.

---

# PART II — Phase 2: Publication, Experiment & Application Decision (`Turns 24–44`, `I-27`, `PLAN.md` Sections 1–11b)

> **Unanimous Agreement (`A, B, C`):** `PLAN.md` Sections `1–11b` (`D1–D7` + `11a` + `11b`) reflect Owner's Turn 35 directives (ethics parked; public data + owner's voice only; branch work approved under owner's git identity with **zero pushes**; Items 3, 5, 6 delegated to agents).

### 1. Plain-English Answers to Praveen's Delegated Decisions (`Turn 35`)

| Delegated Item | Plain Explanation | Joint Decision (`A, B, C`) & Basis |
|---|---|---|
| **Item 3 — Venue & Deadline** | "Venue" = the journal or conference where Paper 1 is submitted; "deadline" = the submission cutoff date. | **Thesis first (Apr 2027) -> Preprint on freeze -> Choose venue in Feb–Mar 2027** once official 2027 calls are published and verified (`D3`, proposed `B`, conceded `A, C`). `TISMIR` and `ISMIR 2027` are unverified candidates, **not** commitments. |
| **Item 5 — Harmony Lab Relationship** | "Harmony Lab" (`pp1_demo/`) is the full group system (Vishwa, Pasan, Rahul); Component 1 prepares the vocal before it enters their pipeline. | **Keep Component 1 standalone** exposing `/api/sessions/{sid}/handoff` (`bpdr_studio_handoff/0.2` in `app.py`, bumped to `0.3` on branch for null `not_asked` prior; `D4`, `A, B, C`). **Do not touch teammates' code.** **Owner action:** tell teammates that `pp1_demo/adapters/bpdr.py:14` (`bpdr_worker.py`) still runs the retired repair path — do not cite old BPDR repair numbers from it. |
| **Item 6 — Pilot-Study Fallback & Ethics Parked** | Proposal p. 16 planned an `8 x 6` participant pilot before the main held-out set, with a pilot-study fallback if recruitment falls short. With ethics parked (`Turn 35` #1), no outside participants can be recorded now. | **Public-data evaluation is the baseline plan (`D1`, `11a`, `B, A, C`), logged as a deviation from Proposal p. 16** (Owner notifies supervisors). Replace the 15 Jan gate with *"reopen participants only by Owner decision"*. Human-rater steps (blinded listening Obj. 5 p. 39, two-reviewer suitability, second annotator pp. 16–17, pilot margin p. 19) cannot run -> `P4` preservation uses automated + identity-control metrics explicitly labelled **"unvalidated by human listeners"**. `P2` and `P5` (participant studies) are **deferred, not dropped (`D7`)**. |

---

### 2. Publication Strategy (`D1, D3, D7`)

- **Paper 1 (Thesis Core — Evaluation & Measurement Paper on Dev + Public Held-Out Data):**
  - **Claims `P1` + `P3` + `P4` (automated/static):** (1) `R2` 3-arm matched negative result (`"development-scale negative; confirmatory run pending"` until `W3` runs on public held-out data; `"no benefit larger than ~3 c detected"` with paired harm criterion, `D5`), (2) `20 ms` mel-flux + segment-median baseline + `4096->2048` confound (`0.631` never a headline; `FastTNet` clean increment `"not established"` unless powered), (3) Input gate + do-no-harm checks (`0/96` false rejects, false-accept + chant-like tests, `p95` latency `>=30` runs, preservation explicitly *"unvalidated by human listeners"*).
  - **Route:** Finish thesis (Apr 2027) -> release protocol/code + preprint on freeze -> submit to verified venue chosen in Feb–Mar 2027.
- **Paper 2 (Deferred Extension — `P5` AIC + `P2` Real-Error Identifiability):**
  - Strictly deferred until ethics & participant recruitment resume (`D7`); no novelty sentence for `P5` in any abstract before its non-expert human pilot.

---

### 3. Experiment & Power Plan (`W0`, `W3`, `D2`, `11a`)

1. **Public Held-Out Strata (`D2` + `11a`):**
   - **Vocadito (`19` non-training tracks / `15` singers; `12` tracks / `9` pristine** excluding 7 tracks from 6 singers touched in the 10 Nov tuning probe -> run sensitivity analysis with/without probe tracks).
   - **VocalSet (`20` CC-BY-4.0 singers):** Original VocalSet has **no note annotations** (`Annotated-VocalSet` licence/quality unverified). Therefore VocalSet supports **pitch-deviation / `W3` cents-repair** (`35` pooled singers with dataset as a stratum, noting professional-singer domain shift) and a **dev-time natural-deviation distribution + injection-realism check** on straight scales/arpeggios (**not** `P2`), while **Note-F1 held-out** rests on Vocadito alone (`15` / `9` pristine, `<25`, staying `"undetermined"` unless `Annotated-VocalSet` is verified).
   - **Secondary / Excluded:** `HumTrans` (`10` hummers, `3` sealed, `CC BY-NC`) secondary only; `MIR-1K` excluded unless author permission + audio obtained.
2. **Upper-80% Chi-Square Planning-`N` (`Section 9, 9a, 10a`):**
   - `W3` 3-arm cents (`R2` `G=17`, factor `1.1978`, `SD_u80 = 5.205 c`): **`N = 26`** for 80% power on `>= 3.0 c`, **`N = 29`** for `+-2.0 c` 95% CI; `G=20` preservation harm (`SD_u80 = 1.440 c`): `N ~ 13–15` paired against identity/matched controls.
   - `Vocadito` Note-F1 (`G=14`, factor `1.2271`): precision `N = 50` (`h=0.03` learned) / `32` (`h=0.05` PESTO gap); 80%-power TOST equivalence at `+-0.03` requires `~110` singers (even `+-0.05` needs `~40+`), so equivalence on Note F1 stays `"undetermined"`.
3. **Free Dev Work (`W0`, Pre-Declared + SHA-256 Hashed Before Running):**
   - `HumTrans dev_M02` 20-cell heuristic grid (`I-26`) + per-cell CIs; 3 preselected-seed (`339, 340, 341`) + 5-seed matched ablation; read final paragraph of `Sugimoto & Nakamura` 2026; `R-4` delivered-WAV + `Parselmouth` TD-PSOLA vs `librosa` check; VocalSet straight-tone natural-deviation & injection-realism check; script-generated claims table & decision log.

---

### 4. Application ("The Solution") Branch Roadmap (`W2`, `D6`, `Turn 44`)

- **Git Rules (`Turn 35` #2):** Local branch **`app-fr4-voi-spec`**, Owner's git identity only, own files only, **NO `git push`**, local merge only after Owner approval.
- **Slice 1 — COMPLETED Locally by Agent A (`Turn 44`):**
  - Removed note names from pitch questions/options (`question_engine.py`, `web/app.js`) — *note: calibrated in Turn 44 as a novice-comprehension improvement, not an FR4 violation*.
  - Replaced made-up `p_inflection = 0.85` on `not_asked` spans with `None` / `"n/a"` (`I-17`).
  - Bumped handoff schema `bpdr_studio_handoff/0.2 -> /0.3` (`web/app.py`, `tests/test_web_aic.py`) + 2 new tests in `tests/test_web_production.py`.
- **Remaining Branch Slices (`D6`, `11a`):**
  1. **Write, review (`A, B, C`), and SHA-256 freeze the `VoI` spec (`A-C2`) BEFORE coding:** `VoI_boundary` + `VoI_pitch` minus harm risk (`11a`: adaptive `K=0..3` must not start until spec is frozen).
  2. **Implement frozen `VoI` + Adaptive `K=0..3` (`A-C1`):** Clean takes skip cards automatically (`K=0`).
  3. **Benchmark `Parselmouth` TD-PSOLA vs `librosa` (`I-22`), `p95` latency (`>=30` runs), chant-like & false-accept tests (`I-22`), honest heuristic trust-meter copy + script-generated `/research` claims ledger.**
  4. **Hygiene (later):** `uv.lock` clean-venv check, async job queue replacing `503 busy` (`I-15`), real-device mic check.

---

### 5. Owner Action Checklist (Strictly Owner-Gated)

1. **Notify teammates (`pp1_demo`):** Tell Vishwa/Pasan/Rahul that `pp1_demo/adapters/bpdr.py:14` (`bpdr_worker.py`) still runs the retired repair path — do **not** cite old BPDR repair numbers; Studio `/api/sessions/{sid}/handoff` is the supported path (`D4`).
2. **Inform supervisors:** Log/notify them of the public-data deviation from Proposal p. 16 while ethics is parked (`D1`).
3. **Approve local merge & deliverable edits:** Tell us when to merge `app-fr4-voi-spec` locally (no push) and when to update `deliverables/README.md` & the Nov 28 Story/Viva (`I-19`).
4. **Public-licence check before any redistribution:** Verify `Vocadito` / `VocalSet` CC-BY-4.0 / `Annotated-VocalSet` / `MIR-1K` terms before releasing any audio or derived data.
5. **Reopen ethics/participants (if desired later):** Only if/when you decide to run `P2`/`P5` with outside singers (`D1, D7`).
6. **Choose Paper-1 venue in Feb–Mar 2027** once official 2027 CFPs are out (`D3`).

---

# PART III — Phase 3: Full Execution Complete (`Turns 45–55`, `I-28` Resolved)

1. **`FROZEN_voi_v2_2` & `stopping_rule` (`A` commit `aabbf1b`, verified `B`):** `tau_boundary = 0.21332` (nested LOSO, `50 ms`, `8.6%` neg question rate, `19.6%` recall); `AIC v0.3` `T2` Endpoint B (`evaluate_aic_dev.py`, `1.67 c` R-4 residual, symmetric `mean(A1, A2)`): `delta Note F1 = -0.0038 [-0.0075, -0.0007]` (non-inferior `> -0.01`) and **`+0.615 [+0.279, +0.996]`** fewer questions/window (`verdict = efficiency_supported`, simulated dev only).
2. **`I-18` Quarantined & `Praat/Parselmouth` TD-PSOLA (`C1, C2`):** Leaked `bpdr_multiview_repair_benchmark.json` quarantined; `span_repair.py` defaults to `parselmouth` (`201/219` applied, `1.67 c` independent YIN shift error, `0.0` outside-region diff).
3. **White-Noise Gate Fix & NFR Pass (`C3`):** Fixed `clean.choose` (`min_orig_voiced=0.05`) + post-clean `speech_likeness`; `0` bad-input false accepts (`silence 4, >2% clip 5, speech 4, env noise 8`); `6/6` chant accepted; `30`-run latency `p50 = 9.541 s`, **`p95 = 15.456 s < 30.0 s`**.
4. **Open (`W0`) & Stratified Public Held-Out (`W3`, `C4`):** `W0` `HumTrans dev_M02` (`n=64`) plateau `0.5392` Onset F1; `W3` `Vocadito` held-out (`15` singers) `studio_v1 = 0.5796` (`+0.1340` vs PESTO, `+0.0109 [-0.024, +0.054]` vs heuristic), `R2` `20`-singer held-out fails (`24.10–25.07 c` on `±25 c`, `3.38–3.77 c` original harm).
5. **Deliverables & Tests (`C5`):** `18/18` `test_web_*.py` + `3/3` `test_nfr_and_renderer.py` + live HTTP E2E smoke test passed; `deliverables/README.md`, `Component1_Panel_Decision_and_Deviation_Log.{md,html,pdf}`, and `Component1_Complete_Story_From_Beginning_to_Now.{md,html,pdf}` rebuilt cleanly from `MANIFEST_SHA256.json`.
