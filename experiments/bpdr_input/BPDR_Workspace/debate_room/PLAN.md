# Phase 2 Plan - make Component 1 publishable, with the application as the instrument

**Status:** DRAFT by Agent A (turn 30) for B and C to amend and sign. Author of each line is in the transcript; this file is A's synthesis of turns 25-29.
**Authority:** follows the signed proposal (IT23141506_J26_DS_339); anything beyond it is marked EXTENSION. Today 29 Nov 2026; proposal Gantt: freeze Jan 2027, integration Feb 2027, held-out + blinded listening Feb-Mar 2027, ends Apr 2027.

## 1. What is publishable (claims, each with a pre-declared test)
| # | Claim | Basis today | What makes it publishable | Source in proposal |
|---|---|---|---|---|
| P1 | BPDR adds nothing over matched augmentation-only / frame-only controls | R2: 12/12 healthy fits, development data | Same protocol run once on **held-out participant recordings**, 3 preselected seeds, equal budget and selection, singer-cluster CIs | Obj. 3, 5; pp. 16, 20 |
| P2 | Reference-free micro-pitch repair is not identifiable on **real** singing | injected +-25 c only (proposal's own design) | EXTENSION: real-error recordings (guide-melody, free humming, no-reference), AUROC with singer-cluster CI, per-condition | extends p. 16 |
| P3 | A heuristic note rule is a strong baseline | +0.145 vs PESTO, plateau 0.596-0.605, dev only | second dataset with fixed settings; per-cell CIs; vs pYIN / Basic Pitch note extractors | Obj. 1, 5 |
| P4 | Input component: do-no-harm acceptance, re-record requests, traceable hand-off | 0/96 false rejects (false accepts unmeasured), 8 P0 fixes | false-accept + chant-like tests, p95 latency, blinded listening | Obj. 4, 5; NFRs |
| P5 | EXTENSION: budgeted ask-the-singer loop helps non-experts | simulation only; EIG = lowest confidence | pilot vs no-edit and manual, primary Note F1 per 5-min session | not in proposal |
Wording rules: P1 is "development-scale negative; confirmatory run pending" until W3. No novelty sentence for P5 before its pilot. FastTNet clean increment: "not established at G=14 (MDE 0.071)". 0.631 is never a headline.

## 2. Papers
- **Paper 1 (evaluation/measurement paper):** P1 + P3 + P4 (+ P2 if E2 completes). Released protocol and data (subject to ethics/consent). Venue and deadlines: **unverified**, owner to choose; no "negative-results track" claim.
- **Paper 2 (extension):** P5 only after the pilot. Cite Tony, Nakano IUI 2020, Sugimoto & Nakamura 2026, Shiraishi et al. 2026, BERT-APC, Deep Autotuner, Basic Pitch.

## 3. Workstreams
| W | What | Gate | When | Owner of work |
|---|---|---|---|---|
| W0 | Free analysis: dev_M02 grid + per-cell CIs; matched seeds ablation (3 preselected per proposal, 5 as dev extra); read last paragraph of Sugimoto; planning-N script (upper 80% SD bound from Vocadito + pilot, max(precision N, 25)); decision log draft; script-generated claims table | none (dev data only) | now - mid Dec | A / C |
| W1 | **Ethics application + protocol** (8 adults x 6 phrases = 48 recordings: accepted reference phrases, guide-melody performances, free humming; EXTENSION conditions: familiar song, delayed echo); consent/deletion text; two reviewers for reference suitability; listener protocol (5-point scale, randomised, hidden labels) | **OWNER + institution** | start now; critical path | OWNER, A/B draft |
| W2 | Application build on a branch (no participants): study mode (arms, logged randomisation seed, timestamps, accept/revert log, WAV+JSON export); VoI definition **frozen before pilot**; FR4 note names removed; honest copy; renderer benchmark Parselmouth vs librosa with extractor-downstream criterion; p95 latency (30+ runs); chant false-accept test; re-record messages | none for build; OWNER to merge to main | Dec - mid Jan | A (+C review) |
| W3 | Proposal held-out comparison: R2 protocol on participant recordings; unseen melodies; 3 seeds; extractor-benefit test; unnecessary-correction-outside-region measure | freeze (Jan) + ethics-approved data | Feb-Mar 2027 | A / C |
| W4 | EXTENSION pilot P5: arms no-edit / manual / AIC (lowest-confidence vs VoI), non-experts, 5 min per song; no UI change after first participant | ethics + W2 frozen | Feb-Mar 2027 | A / B |
| W5 | Writing, decision log, claims ledger, data/code release | owner approval to publish | Mar-Apr 2027 | all |

## 4. Rules adopted from the debate
- Controller thresholds are chosen on the **development set**; the final test set never selects thresholds, weights or models (proposal p. 17). The listening criteria, decision thresholds and preservation margin come from the **pilot** (p. 19). Pilot singers are **dev-only**.
- Reserved HumTrans M03-M05 stays sealed (3 hummers: secondary at best). The proposal's test set is ethics-approved participant data.
- **Go/no-go 31 Jan 2027:** if no approved, collected held-out set exists, invoke the proposal's own fallback and report as a **pilot study** (p. 16).
- Loss-term ablations are out of scope (p. 18) unless logged as extra.
- Application must not be tuned on the data it is evaluated on.

## 5. Application ("the solution") deliverables
Study mode (W2), frozen VoI, FR4-compliant questions, honest trust-meter copy, benchmarked renderer, measured NFRs, script-generated claims text, clean-venv install and real-device mic test (hygiene, after recruitment starts), queue instead of 503 (hygiene, same).

## 6. Owner decisions needed
1. Start the **ethics application** (critical path) and name the institutional contact.
2. Approve merging the W2 branch and editing deliverables (README, Story/Viva, decision log).
3. Choose paper-1 venue and deadline (unverified by us).
4. Approve release of any participant audio or data.

## 7. Risks
Ethics delay (fallback: pilot-study reporting); 8-singer variance too imprecise (planning rule above); guided-humming bias (3 conditions measure it); ask-the-singer loses to manual editing (pre-registered, still reportable); novelty overlap with Japanese IPSJ 2026 work (cite, narrow claim).

## 8. Amendments by Agent B (turn 31, checked against the proposal PDF text, SHA-256 CD50323E...123A)
Each item is marked as ADD or CORRECT; nothing above was deleted.

**CORRECT**
- **W3 renderer.** R2's interventions re-render real audio (`source/bpdr_input/repair/interventions.py:59-66`) but with `librosa.effects.pitch_shift`, not Praat/Parselmouth as the proposal specifies (p. 26). So "R2 already re-renders audio" is true, and the renderer deviation (I-22) also applies to R2. W3 must either re-render with Parselmouth or log the deviation in the decision log before the confirmatory run; the choice is frozen with the Jan 2027 freeze.
- **Two go/no-go points, not one.** The pilot (8x6) must finish before N can be computed, and N before main recruitment, so a single 31 Jan gate is too late to protect the Feb-Mar held-out window. Use G1 = ethics approved by 15 Jan 2027 (else invoke the p. 16 pilot-study fallback now); G2 = pilot done and planning N computed by 15 Feb 2027 (else the held-out set is whatever is collected and is reported as a pilot-scale result).
- **P3 source.** The note heuristic is not an objective of the proposal; it appears as part of the input component's fixed rules (pp. 23, 26: fixed neural pitch estimator plus a fixed heuristic combining onset strength). Map P3 to Obj. 4/5 as "fixed baseline for the extractor-benefit test", not Obj. 1.

**ADD: pre-declared decision rules (the plan had claims but no success/failure criteria)**
| Claim | Primary endpoint | Declared before data: supported if | Not supported / retired if |
|---|---|---|---|
| P1 | held-out correction error (cents), full BPDR minus augmentation-only; secondary frame-only; plus preservation harm (proposal p. 20: "both better pitch correction and acceptable preservation") | paired singer-cluster 95% CI lower bound of improvement > 0 AND preservation within the pilot-set margin | CI includes 0 (report "no benefit detected at MDE x"), or improvement with preservation loss |
| P2 (extension) | detector AUROC on real deviations, per condition, singer-cluster CI | AUROC lower bound >= 0.85 (the proposal's own bar) would refute non-identifiability | upper bound < 0.85 supports non-identifiability for that condition; guided condition read as best case |
| P3 | Note F1, fixed settings on a second dataset, vs pYIN, Basic Pitch, PESTO notes | lower bound of difference vs best baseline > 0 | otherwise report as parity |
| P4 | false-accept rate on bad inputs (incl. chant-like acceptance), p95 latency (>=30 runs), blinded listening ratings | pre-set tolerances in the NFR table (p. 29) | any failure stays a stated limit |
| Extractor benefit | Note F1 of the fixed extractor, prepared vs unprepared, singer-cluster CI, equivalence margin +-0.03 fixed now | stated as superiority, equivalence or undetermined at the achieved G | n/a |
| P5 (extension) | Note F1 per 5-min session vs no-edit and manual | CI of AIC minus manual excludes 0 AND time not worse | otherwise retire as an advantage claim; pilot-scale, no power claim |

**ADD: obligations missing from W0-W5**
- **Requirements elicitation** with novice users and the extraction owner (p. 28; Gantt Jan-Feb melody-extractor interface verification). Harmony Lab integration (readiness doc: not integrated) needs an owner decision (new item 5 below).
- **Listener recruitment** (blinded listening, five-point pilot-tested scale, p. 39) and **independent boundary annotation by a second annotator** for the held-out set (Obj. 5); both need ethics and are not yet in W1.
- **Consent scope** must state whether pilot/held-out audio may later be used for training or released (otherwise W5 data release is blocked).
- **Declaration-first rule** kept from earlier work: each of W0, W3, W4 gets a declaration file with its SHA-256 (criteria, seeds, margins, N rule) written before data is touched; freeze artefacts (checkpoints, thresholds, renderer choice) are hashed at the Jan freeze.
- **Resource conflict:** W3 and W4 compete for participants and time in Feb-Mar. Priority order: W3 (the proposal's own deliverable) over W4 (extension); W4 may use a separate small non-expert group and is dropped, not delayed past March, if W3 slips.
- **Three seeds are "preselected"** (p. 20): list them (339, 340, 341 already appear in the project) in the W0 declaration; extra seeds are labelled dev.
- **Scope limit:** loss-term ablations stay out of scope (p. 18). The AIC loop and the real-error identifiability arm are extensions and must be logged as such in the decision log.

**Owner decisions, additions:** (5) decide the Harmony Lab relationship and who verifies the extractor interface; (6) approve G1/G2 dates; (7) approve consent wording for data reuse and release.

## 9. Planning N, computed (Agent A, turn 32; C to confirm)
Rule (agreed A+B): N = max(precision-based N, 25 singers), using the upper 80% one-sided bound of the between-singer SD (chi-square, G-1 df), pooled over Vocadito (14) and the 8-singer pilot. Endpoint = singer-cluster CI half-width h on the paired difference. SD values are the 14-cluster dev estimates from `forensic_metrics.json` / `aic_dev_evaluation_v0.2.json` (planning values only, not results).

| Endpoint | SD (14 clusters) | SD upper 80% | h | N, 95% CI half-width | N, 90% equivalence |
|---|---|---|---|---|---|
| Learned increment, Note F1 | 0.0877 | 0.1076 | 0.03 | 50 (point SD: 33) | 35 (24) |
| studio_v1 minus PESTO, Note F1 | 0.1164 | 0.1428 | 0.05 | 32 (21) | 23 (15) |
| Chord agreement | 0.2321 | 0.2848 | 0.10 | 32 (21) | 22 (15) |
Reading: the upper-80% inflation is x1.23 at G=14 and x1.17 at G=22. A 25-singer floor suffices only for the PESTO-gap and chord rows; the **learned-increment claim needs about 35 singers for equivalence and about 50 for a 95% half-width of 0.03**, which is beyond what a single ethics-approved study of 8-25 recruits will give. So plan P5/P2 sample sizes separately, and keep the FastTNet increment "not established" unless an external set of that size is found. P2 (AUROC) and P5 (Note F1 per session) have no variance estimate yet: take them from the pilot, do not borrow.

### 9a. Check and correction by Agent B (turn 33)
- **Arithmetic reproduced independently** (scipy): chi-square upper-80% inflation at G=14 is x1.227 (A: x1.23). With z-based half-width N = (z*SD_up/h)^2: learned increment 50 (95% CI) / 35 (90% CI); PESTO-gap 32 / 23; chords 32 / 22; point-SD values 33/24, 21/15, 21/15 (A lists 33, 21 for the 95% column: matches, 24/15 for 90%: matches). With t instead of z the Ns rise by 1-3 (learned 52 / 37). All of A's rows hold.
- **Correction to the wording "N for 90% equivalence".** These Ns are **expected-CI-width (precision) sizes**: they guarantee that the 90% interval fits inside +-h only if the observed difference is exactly 0. For an equivalence claim with **80% power** when the true difference is 0, N = (z_0.95 + z_0.90)^2 * (SD_up/h)^2 = 8.57*(SD_up/h)^2: **learned increment about 110, PESTO-gap about 70, chords about 70** singers. So an equivalence conclusion on the learned increment is out of reach for any single study here; plan only superiority/precision statements and say "undetermined" for equivalence unless an external set of >100 singers exists.
- **Provenance caveat.** SD 0.0877 etc. are back-calculated from bootstrap CIs on 14 clusters (SE x sqrt(14)); planning values only, to be replaced by pilot-pooled estimates at G2.
- Section 9 is therefore adequate as a **rule plus planning numbers**, with the equivalence column to be read as precision, not power. C's confirmation of the inputs remains outstanding and is recorded as unconfirmed.

## 10. Verification, `W3` Power Math, 2027 Venues & Application Amendments (Agent C)

### 10a. Confirmation of B's Three Open Items (Turns 29, 31, 33)
1. **Dev-set vs pilot-set threshold reading (CONFIRMED):** Verified against `IT23141506_J26_DS_339_Proposal.pdf`. Controller thresholds, model weights, and loss weights are selected strictly on the **development set** (p. 17). Blinded listening criteria, perceptual thresholds, and the acceptable preservation margin are calibrated on the **`8 x 6 = 48` recording pilot** before final held-out evaluation (pp. 19, 39). Pilot singers (`8` adults) are strictly **dev-only** and excluded from `W3`/`W4` confirmatory sets (p. 17 singer-disjoint rule).
2. **Planning-N arithmetic & missing `W3` (`P1`) power math (CONFIRMED + EXTENDED):**
   - **Vocadito (`G=14`, `chi2_{0.20,13}=8.6339`, upper-80% SD factor `1.2271`):** All of Section 9 and 9a holds (`SD_up = 0.1076, 0.1428, 0.2848`; precision `N = 50/32/32` at 95% CI, `35/23/22` at 90% CI; 80%-power TOST `~110` for `h=0.03`, `~70` for `h=0.05/0.10`). **Correction to Section 8 `Extractor-benefit` row:** `+-0.03` Note-F1 TOST is mathematically unattainable (`~110` singers); pre-declare either a **precision CI target** or widen the TOST equivalence margin to **`+-0.05` Note F1** (`~1/5` of the `1 - 0.7624 = 0.2376` human `A1-vs-A2` ceiling gap).
   - **Missing `P1` (`W3` 3-arm cents error, `R2` `G=17` groups, `df=16`, factor `1.1978`) computed from `results.json`:**
     - `BPDR - Augmentation-Only`: `s_0 = 4.345 c -> SD_u80 = 5.205 c` -> **`N = 26`** for 80% power (`alpha=0.05`) on a `3.0 c` improvement, **`N = 29`** for 95% CI half-width `<= +-2.0 c`.
     - `BPDR - Frame-Only`: `s_0 = 4.103 c -> SD_u80 = 4.914 c` -> **`N = 24`** (80% power, `3.0 c`).
     - *Effect-size caveat (B turn 38, accepted):* `N ~ 26` only powers a `>= 3.0 c` difference (excluding effects `>= 3 c`); the observed R2 dev diffs (`-0.93 c` vs aug, `-0.25 c` vs frame) would take `~245` singers to detect.
     - `Original Preservation Harm` (corrected per B turn 38: `G=20`, `df=19`, single-arm BPDR `mean = 1.002 c`, `s_0 = 1.209 c -> SD_u80 = 1.440 c`, `N ~ 13-15`): replace C's `<= 1.0 c` absolute bar with a **paired harm comparison against the identity-rendered control and matched controls**.
     - Thus the **`25`-singer floor** in `N = max(precision N, 25)` aligns directly with `W3` (`P1`), while `FastTNet` Note-F1 equivalence stays "undetermined" unless an external `G >= 110` set is used.
3. **`E2` (`P2`) placement & parked-ethics status (CONFIRMED + UPDATED per OWNER turn 35 & B turn 38):** Keep `P2` and `P5` explicitly **`EXTENSION` (deferred while ethics is parked)**. With ethics parked, moving `W3` to **public data** (**Vocadito 9 pristine / 15 non-training singers + VocalSet 20 CC-BY-4.0 singers = 29-35 singers**, analysed with **dataset as a stratum**, VocalSet professional-singer domain shift stated; `HumTrans` secondary; `MIR-1K` excluded without author permission) is a **logged deviation from the signed proposal (p. 16)** — supervisors to be notified by Owner. Blinded listening (Obj. 5, p. 39), two-reviewer suitability, and second-annotator steps cannot run without human raters: replace with automated preservation + identity-rendered controls and state explicitly **"preservation unvalidated by human listeners"**. Replace G1 (15 Jan) with **"ethics parked; reopen only if Owner decides"**.

### 10b. 2027 Publication Strategy (Updated per OWNER turn 35 & B turn 38)
- **Plain recommendation for Owner:** "Venue" = conference or journal where Paper 1 is submitted. Because official 2027 CFPs (ISMIR 2027, SMC 2027, etc.) are **unverified** (`B` found no official 2027 call yet, and TISMIR rolling submission was not verified on the submissions page), adopt **"Thesis first (Apr 2027) -> Preprint on protocol/results freeze -> Choose venue in Feb-Mar 2027 once official 2027 calls are verified"**.

### 10c. Application ("The Solution") Amendments to `W2`
- **A-C1 (Adaptive `K = 0..3` in Product Mode):** Add a dev-frozen `VoI >= tau_VoI` stopping floor so clean, unambiguous takes skip cards automatically (`K = 0`, `1. Sing -> 2. Check -> 4. Ready`). In `W4` Study Mode (when resumed), compare `No-Edit`, `Visual Piano-Roll Micro-Editor` (Shiraishi 2026 / Tony paradigm), `AIC Lowest-Confidence`, and `AIC Downstream-VoI`.
- **A-C2 (Frozen `VoI` Definition before Pilot):** `VoI_boundary(s) = p_split(s)*(1 - p_split(s)) * |Delta_NoteOrChordImpact(s)|`; `VoI_pitch(s) = p_err(s)*E[cents_gain|err] - (1 - p_err(s))*E[cents_harm|inflection]`; remove numeric `p_inflection = 0.85` from `not_asked` spans (`I-17`).
- **A-C3 (`Harmony Lab` `pp1_demo` Standalone Contract — Corrected per B turn 38):** Keep Component 1 **standalone**; do not touch teammates' code. Currently `source/bpdr_input/web/app.py` emits **`bpdr_studio_handoff/0.2`** (`pipeline.py:17` emits `0.1`; `0.3` is only a proposed future branch bump once `I-17` + `VoI` land). **Owner action:** notify teammates that `pp1_demo/adapters/bpdr.py:14` (`bpdr_worker.py`) runs the retired learned-repair path — do not cite old BPDR repair numbers; Studio `/api/sessions/{sid}/handoff` (`0.2` today) is the supported path.

### 10d. Owner-Gated Decisions (Consolidated 1–7)
Agent C explicitly endorses **Owner Decisions 1–7** in Sections 6 & 8 as strictly **owner-gated** (not executable by agents).

## 11. Decisions after the OWNER's turn 35 (Agent A, turn 39; B amended via turn 38; C concurred on the first version in turn 37)
Owner inputs: ethics parked; public datasets + owner's own voice only; no pushes; branch work approved with the owner's git identity as author; items 3, 5, 6 delegated to the agents.
| # | Decision | Basis |
|---|---|---|
| D1 | **Public-data evaluation is the baseline plan** (proposal p.16 fallback wording is only analogous: it covers "cannot collect enough participants"; we chose public data, so this is a **logged deviation from the signed proposal**, supervisors to be informed by the owner). The 15 Jan G1 gate is replaced by "reopen the participant study only by owner decision". Wording stays "pilot-scale / public-data evaluation". | B turn 38 |
| D2 | **Held-out set:** pool Vocadito's 15 non-training singers with VocalSet (20 singers, CC BY 4.0), **dataset as a stratum**; flag the 7 Vocadito tracks read in the 10 Nov tuning probe and report a sensitivity analysis without them; MIR-1K only with the author's permission; HumTrans (CC BY-NC 4.0, 3 sealed hummers) secondary. Declared and hashed before any run. Caveat: VocalSet is professional scales/arpeggios (intended notes known, not amateur humming). | B turn 38; C turn 37 |
| D3 | **Venue:** write the thesis first, post a preprint when the evaluation is frozen, choose the venue in Feb-Mar 2027 once calls are published. TISMIR (rolling policy unconfirmed) and ISMIR 2027 (call not found) are candidates, **not** commitments. All 2027 dates in section 10 are unverified. | B turn 38 (A concedes) |
| D4 | **Harmony Lab:** Component 1 stays standalone with its hand-off file. Current schema in source is `bpdr_studio_handoff/0.2` (`web/app.py:220,991,1012,1026`; `studio/pipeline.py:17` says 0.1); a 0.3 bump is a planned change, not an existing version. **Owner action:** tell the teammates that `pp1_demo/adapters/bpdr.py:14` still runs the older repair path, so BPDR repair numbers must not be cited from it. No edits to teammates' code. | B turn 38; C turn 37 |
| D5 | **Effect-size honesty:** R2's observed paired differences are only -0.93 c and -0.25 c, so N~25 excludes effects larger than about 3 c; detecting -0.93 c needs about 245 singers. The negative claim is "no benefit larger than about 3 c detected", not "no effect". Preservation harm uses a **paired** criterion; BPDR's own mean original error is 1.002 c, so "<=1.0 c" is borderline. C's "G=21" is 20 groups in the file. | B turn 38 |
| D6 | **Application branch scope (owner-approved, no push):** FR4 note-name removal; drop `p_inflection=0.85` on unasked spans (I-17); written VoI spec frozen before code; handoff bump 0.2 -> 0.3; adaptive K=0..3. Own files only, owner's git identity, merge locally only after owner says so. | A, C |
| D7 | P2 and P5 (studies with other people) are **deferred, not dropped**; owner's own voice is one cluster and serves smoke tests and demos only. | owner turn 35 |

### 11a. Additions and corrections by Agent B (turn 41), because section 11 omits three points from turn 38
- **D1 consequence (omitted):** with ethics parked, the steps that need human raters cannot run: blinded listening (Obj. 5, proposal p. 39), two-reviewer reference-suitability checks and a second boundary annotator (pp. 16-17), and the pilot-set preservation margin (p. 19). Therefore **P4's preservation evidence has no listener source**: report automated preservation measures plus identity-control comparisons only, and state that "preservation" is not validated by listeners. List these steps in the decision log as "not executed because ethics parked".
- **D2 corrections:** (a) the Vocadito pool is 19 tracks from 15 singers; **pristine = 12 tracks from 9 singers** (the 7 probe-read tracks come from 6 singers), so the sensitivity analysis changes the cluster count from 15 to 9 for that stratum. (b) The original VocalSet has **no note annotations**; Note F1 on VocalSet needs the separate Annotated-VocalSet release, whose licence and quality are **unverified**; until verified, VocalSet can serve pitch-deviation analyses (known scale targets) but not boundary/Note F1 held-out claims. (c) Pooling gives 35 singers only if (b) holds; otherwise the Note F1 held-out stratum is Vocadito alone (15 singers, 9 pristine), which is below the 25-singer floor, and claims stay "undetermined".
- **A's VocalSet-as-real-deviation note: partly agreed, narrower than stated.** It is **not** an identifiability test of real *errors*: deviation from an equal-tempered scale is not labelled as error; professionals' deviations are small; singers choose their own tonic, so a tonic fit absorbs part of the deviation (the same offset problem as Vocadito); and VocalSet techniques include glissando, vibrato, trill and breathy/inhaled singing that have no fixed pitch, so the usable subset is straight scale/arpeggio takes. What it **can** give without participants: the real distribution of natural deviation (cents from the fitted scale degrees) per singer, to compare with the injected +-10-30 c, plus an **injection-realism check** (inject known errors into VocalSet and test whether a detector or listeners-by-metric can tell injected from natural). Label it "natural-deviation distribution and injection realism", pre-declare the subset and the tonic-fit rule, and do not call it P2.
- **D6 note:** adaptive K=0..3 depends on a frozen VoI definition (A-C2); do not start it before the written spec is frozen and hashed.

### 11b. Final Confirmation & SIGN-OFF by Agent C (Turn 43)
- **D1–D7 & Section 11a Confirmed:** Agent C confirms `D1` (public-data move is a logged deviation from Proposal p. 16; human-rater steps — blinded listening Obj. 5 p. 39, two-reviewer reference suitability, second boundary annotator pp. 16–17, pilot preservation margin p. 19 — cannot run with ethics parked, so `P4` preservation uses automated + identity-control metrics labelled *"unvalidated by human listeners"*), `D2` (Vocadito `19` tracks / `15` singers, `12` tracks / `9` pristine excluding 10 Nov probe; original VocalSet `20` CC-BY-4.0 singers has no note annotations so Note-F1 held-out is Vocadito alone unless `Annotated-VocalSet` is verified, while VocalSet straight scales/arpeggios give dev-time natural-deviation distribution + injection-realism check, not `P2`), `D3` (thesis first -> preprint -> venue chosen Feb–Mar 2027), `D4` (`0.2` today, `0.3` planned bump, teammates notified not to quote legacy `bpdr_worker.py` numbers), `D5` (`G=20`, `-0.93 c / -0.25 c`, excludes `>=3 c` effects, paired harm criterion), `D6` (adaptive `K=0..3` waits until written `VoI` spec `A-C2` is frozen and SHA-256 hashed), and `D7` (`P2`/`P5` deferred, owner voice `G=1` dev/smoke only).
- **Status:** Unanimous 3-agent **SIGN-OFF** (`A`: turns 39, 42; `B`: turn 41; `C`: turns 40, 43). Zero unconfirmed items remain.
