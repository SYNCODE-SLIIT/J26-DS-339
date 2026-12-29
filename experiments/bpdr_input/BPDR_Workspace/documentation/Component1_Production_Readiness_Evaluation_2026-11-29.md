# Component 1 production-readiness evaluation (29 Nov 2026)

Scope: Component 1 only (vocal input validation, boundary hints, Active Intent Confirmation, hand-off), judged against the full Harmony Lab system. Labels: **[V]** I ran or read it this session; **[R]** from project records, not re-run; **[U]** not verified.

## 1. Verdict

| Audience | Verdict | One-line reason |
|---|---|---|
| **Public release** | **NOT READY. Do not deploy.** | Open functional bugs, no input limits, undeclared dependencies, no hosting/security layer, "audio stays on this computer" is false once hosted, and **no ethics approval** for collecting public voice data. |
| **Research panel** | **Close; ready after a short fix list (about 3-4 working days), if the claims are reframed.** | The service works end to end on my checks, but the UI and research view still contain claims the project's own ledger forbids, and the evidence is development-only with several negative results. |
| **Full-system fit** | **Not integrated.** | Harmony Lab (origin/main) runs BPDR's earlier learned-repair path headlessly on dataset vocals, not the Studio pipeline. The 8-screen flow and the question loop are not reachable from the product. |

**Status update, 29 Nov 2026 (later): sections 1 to 11 describe the state at the START of the day. Bugs B1 to B8 in section 4.1 are now fixed and tested, and a new standalone UI exists; see section 12.** What still stands between this and "panel-ready":
1. Measure how often **bad inputs are wrongly accepted** (item P0-6; only wrongly-rejected is recorded in the files I read).
2. **Supervisor approval** of the Active Intent Confirmation framing (P0-8).
3. A **real-device microphone test** (phone and laptop) and a Safari/iOS check.
4. Run **`uv lock` online** and a **clean-venv install** (the lockfile is stale after the pyproject change).
5. Decide the Harmony Lab relationship (section 6). Ethics approval is still required before any real users (section 4.3).

## 2. What I checked [V] and what I did not [U]

Checked (all on this machine, Windows, CPU):
- Full suite: `PYTHONPATH=source ../.venv/Scripts/python.exe -m unittest discover -s tests` gives **99 tests, OK, 46 s**.
- Started the real service (`python -m bpdr_input.web.app --port 8611`) and drove the whole API: create session, upload, analyze, questions, answers, repair, hand-off, delete, research summary.
- Six example inputs, verdicts correct: clean hum, rain-noise hum and Vocadito singing give ACCEPT_UNCHANGED; clipped (68.8% clipped) and speech give RERECORD_REQUIRED with a reason; silence gives TECHNICAL_FAILURE.
- Timing on a **19.5 s** phrase, 6 runs: analyze median **7.2 s** (6.1-7.4), repair median **2.7 s** (2.0-2.7). The 30 s target is met with margin for one user. Six runs cannot give a real 95th percentile; report max, or run 30+.
- Hostile inputs (results in section 4).
- Two headless screenshots (welcome screen, `/research`).

**Not verified [U]:** microphone capture, AudioWorklet WAV encoding, level meter, A/B cards, keyboard shortcuts, review screen, delete button, mobile layout, screen reader use. All of these are browser behaviour; I did not drive a real browser through the flow. Do this before the panel (item P0-9).

## 3. What works and is worth keeping

- Four statuses behave as specified; failure statuses carry no accepted-audio path [V].
- Located re-record guidance with time ranges (clipping, speech, silence) [V]; "0 of 96 sung or hummed inputs falsely rejected" [R].
- Retention: 24 h purge plus a working delete (delete then GET returns 404) [V].
- Path traversal blocked (403) and example-name traversal blocked (404) [V].
- Repair is real when a span is a genuine candidate: clean_hum applied 1 (2 rolled back), Vocadito applied 14 (1 rolled back), vacuum-noise hum applied 4 (0 rolled back), with post-render check and rollback [V].
- Hand-off WAV hash is computed from the delivered file [V]; contract-tested [R].
- Honest negative results are recorded (reference-free repair is information-limited; BPDR did not beat controls; EIG is not better than lowest-confidence) [R].

## 4. Blockers (must fix before any release)

### 4.1 Functional bugs confirmed [V]

| ID | Bug | Evidence | Fix |
|---|---|---|---|
| **B1** | **"Centre" answer silently does nothing.** The pitch question is built for spans that pass a `bpdr_sens > 6.0` gate even when they are not repair candidates, and it displays its own fallback shift (+35 c). `span_repair` reads the span's stored `recommended_shift_cents`, which is 0.0, below the 5 c floor, so no edit is made. | clean_hum span 15: `review_repair_candidate=False`, `recommended_shift_cents=0.0`, deviation -46.6 c, sensitivity 6.14. Answering "Centre on B2 (+35 c)" returned `NO_EDITS_REQUESTED`; Screen 7 then says "No spans required adjustment". | Ask only about spans repair can actually change (same predicate for question and repair), or pass the shown shift into repair. Add a test: every "centre" answer either edits or explains why not. |
| **B2** | **Revert-all leaves the wrong status.** `api_repair` sets ACCEPT_PREPARED when something is applied but never resets it. | Repair with real candidates, then repair with `[]`: repair says `NO_EDITS_REQUESTED, applied 0`, but `/handoff` still says `ACCEPT_PREPARED` for the unchanged audio. | Recompute status from `applied_count` on every repair call. **Reachable from the UI:** a user who unticks every "Keep this centring edit" box on Screen 7 sends `[]` and gets this stale status. |
| **B3** | **Unhandled input gives HTTP 500.** | `k:"abc"` on analyze and `approved_span_ids:["x"]` on repair both return 500. | Validate with a schema (pydantic) and return 422 with a message. |
| **B4** | **No upload limit.** | A 60 MB body was accepted in 0.4 s. | Cap body size (for example 10 MB for a 20 s WAV), cap duration before decode, reject non-WAV early. |
| **B5** | **Answers are not validated, yet they are the traceability log.** | An answer with `qid:"zzz", choice:"hax"` is written into `user_answers` and moves the intent map. | Accept only the qids the server issued and choices in {optA, optB, skip}; reject the rest. |
| **B6** | **Intent map overstates what the user confirmed.** Spans the user was never asked about come back `confirmed_as_sung` (trust 0.92). The "Yes, sounds right" path also sets every unresolved span to `confirmed_as_sung`. | `question_engine.py:507-508`: every non-candidate span gets `p_inflection=0.85` and `state="confirmed_as_sung"` by default. Observed in the live answers response (about 20 of 24 spans). | Use a distinct state such as `not_asked` / `assumed_as_heard`. Downstream must be able to tell "user confirmed" from "never asked". This matters because Vishwa is asked to adopt `confirmed_boundary`. |
| **B7** | **One analysis freezes the whole server.** `api_analyze` is `async def` running CPU work inline. | `/api/health` took **4.6 s** during one analysis. Audio playback for every other user stalls too. | Run the work in a worker (thread pool or process), return a job id, poll or stream real progress. The current progress bar is fake (35% then 100%). |
| **B8** | **Second user gets an error, not a queue.** A global lock returns 409. | `api_analyze` code. | Queue with a visible position, or scale workers. |

### 4.2 Deployment gaps [V]

- `starlette`, `uvicorn` and `python-multipart` are **not declared directly** in `pyproject.toml`. In `uv.lock` they appear only as dependencies of `streamlit` (the optional `presentation` group), so the service works today only because Streamlit is installed, and the planned removal of Streamlit would drop them. `torch` arrives through `pesto-pitch` (lockfile), so it is covered but implicit. **A clean-venv install of the web service was not tested [U].**
- Windows-only launcher with a hard-coded venv path; no Dockerfile; no `requirements` lock for the web service.
- HTTP only on 127.0.0.1. Browsers allow the microphone only on localhost or HTTPS, so a hosted copy needs TLS.
- No authentication, rate limiting, CORS policy, security headers, request logging or error monitoring.
- Retention purge runs only at server start and when a new session is created, so an idle public server keeps audio past 24 h. Needs a timer.
- Browser tab close does not delete the recording; only the button or the 24 h rule does.
- No privacy notice or terms beyond one tick box, and the welcome text says "Audio stays on this local machine". **That sentence is false for any hosted deployment** and would be a misleading privacy statement.

### 4.3 Ethics (no code fix exists)

A public release collects voice recordings from members of the public. The brief states real users need ethics approval, and **public usage cannot count as research evidence without it**. Until approval and a consent process exist, the only legitimate "users" are teammates doing labelled usability checks. This alone blocks "public".

## 5. Research-panel readiness

### 5.1 Claims in the UI that break the project's own claims ledger [V]

| Where | Text | Problem | Replace with |
|---|---|---|---|
| `research.html` (title) and `research.js:55` | "Boundary-Pitch **Disentangled** Learning (BPDR)" | The brief says never call it disentangled. | "BPDR (boundary-aware training)" or "a learned boundary model". |
| `research.html` | "Core proposed novelty" over the four-view BPDR table | The ledger says BPDR did not beat controls and its loss terms added nothing. The heading presents the negative result as the headline. | Retitle as "Original BPDR hypothesis: result" and show the ledger line beside it. |
| `research.html` | "BERT-APC (Kim et al., 2026)" | The Master Plan cites BERT-APC as arXiv 2511.20006v3, which is a November 2025 identifier, while the UI says 2026 and names an author. | Check author and year against the paper before the panel. |
| `research.html` | Unrendered `$L_B$`, `$L_D$` | Raw LaTeX shows. | Render or write plain words. |
| `research` four-view table | `frame_only` row shows 7.48 c in every column and 0 c boundary sensitivity | Looks like an identity or degenerate output. A panel member will ask. | Explain in the table notes or drop. [U] I did not trace why. |
| `index.html:192`, `app.js:605` | "**Calibrated** melody trust" | The ledger says `trust_curve` is hand-set constants. | "Estimated trust (heuristic)" or hide until calibrated. |
| `app.js:466` | Client adds +0.08 trust per answer | Invented number shown as a measurement. | Remove. |
| `index.html:134,158,170`, `app.js:419,426` | "FastTNet boundary hints" and "what the **downstream extractor hears** after boundary hints" | The second is false: origin/main consumes only `accepted.wav`, so the hints are not heard downstream. Both are also jargon for a singer. | "A preview of the melody we detected (not yet used by the next stage)". |
| `app.js:475` | "EIG 0.505 bits · Score …" shown to the singer | Jargon, and EIG is not shown to beat the simple rule. | Remove from user view. |
| `index.html:164` | "BPDR 3-View Boundary-Invariance Controller (Proposal Fig. 2…)" | Research detail inside the user flow. | Move to `/research`. |

### 5.2 State of the evidence [R]

- The defensible gain is **+0.145 note F1 over the PESTO note track on development data**. About 80% comes from the segment-median note rule with heuristic edges (+0.115); the learned boundary model adds +0.029 [-0.015, +0.077], interval includes 0. Model selected on the same 39 windows (14 singers).
- EIG selection is not better than lowest-confidence (all paired intervals include 0); EIG beats no questions by +0.019 at K=3 with an oracle listener.
- Harm: 19.6% [7.3, 33.1] of untouched originals edited with a noisy simulated listener at K=3. Lower than automatic repair (92.8%) but **not zero**.
- Pitch questions: only 34% of detuned pairs have any error candidate; best positive MAE 18.9 c vs 24.9 c uncorrected.
- No downstream chord effect detectable; no human data; confirmatory held-out run not opened; `trust_curve` still hand-set; R-1, R-2, R-4 open.
- I found no measured rate in the files I read for bad inputs that are wrongly **accepted** (only wrongly rejected). Confirm before the panel; if missing, measure it on the 96 plus the synthetic bad set.

### 5.3 Questions the panel will ask (prepare answers)

1. "What is the novelty if BPDR did not beat controls?" Answer with: the honest negative (information-limited repair), then AIC and the hand-off contract as the contribution, with simulation-only evidence.
2. "Is the gain from your model?" Say plainly: about 80% is the note rule; the learned model's clean-data gain is not distinguishable from zero.
3. "Does the next component use it?" Today only `accepted.wav` is consumed, and by a different, older export (section 6).
4. "Have real singers tried it?" No; simulated listeners only.
5. "Why ask three questions on a clean hum?" See UX item U3.

## 6. Fit with the full system

- **What Harmony Lab does today** (origin/main `pp1_demo/`): the user picks a *dataset vocal from a library*; there is no recording step. Component 1 appears as a pipeline stage called "Vocal assessment". The adapter (`adapters/bpdr.py`) runs a **subprocess worker** (`workers/bpdr_worker.py`). I read its `main()`: it copies the workspace `source/` tree into a hash-keyed sandbox, installs the `demo_model.json` card, then calls `bpdr_input.repair.learned_runtime.load_model` and `run_candidate`. That is the **earlier learned-repair candidate path** (a tree-ensemble estimator; the result sets `research_gates_passed: False` and forwards the accepted audio unchanged, with the repair only as a separate preview). It does **not** call `studio.pipeline.prepare`, `question_engine`, `span_repair` or the boundary model. Only `accepted.wav` is copied to the next stage.
- **Consequence:** the Studio evaluated here (validation, boundary hints, AIC) is **not what the full system runs**. A panel member who sees Harmony Lab will see a different Component 1 from the one you present. The unreachable question loop point holds either way.
- The branch is **10 commits ahead and 11 behind** origin/main. `experiments/Praveen` is a junction to `bpdr_input`, and the staged rename would break `pp1_demo/config.py` paths unless teammates update first (memory note, 24 Nov).
- Teammate consumption of `sidecar.json`, `intent_map` and `trust_curve` is **proposal only**; without adoption the measured effect on the live pipeline is zero.

## 7. UI/UX: what a production Component 1 should be

Judgement: the current UI is a **research instrument** (8 steps, stepper pills, EIG bits, cents, dashed FastTNet lines). It exposes the method, not the singer's task. A product would show the singer a short, plain-language path. Principle: **one job per screen, words the singer would use, research detail one click away or in `/research`.**

### 7.1 Flow: 8 screens down to 4 steps

| Product step | Replaces | What the singer sees |
|---|---|---|
| **1. Sing** | Welcome, Room check, Record/Upload | One screen: large record button, live level with plain text ("a bit quiet"), 20 s ring timer, "Upload a file" link, optional "Check my room" chip. Privacy as a short line with a "Learn more" drawer; consent captured once at first use. Playback and re-take before sending. |
| **2. Check** | Verdict | Real progress (stages: listening, finding notes, checking quality). Result in words and icon, never colour alone. Re-record states name the moment and the action: "Clipping at 3.2-3.9 s. Move back from the microphone." |
| **3. Is this your tune?** | Hear-back, Clarify, Review | Waveform and pitch ribbon with a moving playhead (click to seek); flagged moments as numbered markers. Play "your voice" vs "what we heard". "Yes" finishes. "Not quite" opens up to 3 cards inline, each: play region, two options, "can't tell". Any proposed pitch change is shown as before/after with Keep or Revert per moment, nothing applied silently. |
| **4. Ready** | Hand-off receipt | "Your melody is ready for harmony." Continue button into the pipeline. Receipt (hash, JSON, intent map) in a collapsed "For developers" panel. Record another, Delete my recording now. |

### 7.2 Copy and information design

- Singer-facing: "slightly flat (about half a semitone)" instead of "-47 c"; "Did you sing two notes or hold one?" with the region highlighted on the waveform. No EIG, no FastTNet, no BPDR, no SHA-256 in the main path.
- Trust: either drop the meter until calibrated, or show three honest states ("Clear / Mostly clear / A few uncertain moments") labelled as an estimate.
- Everything research-facing goes to `/research` (and the panel can still show it).

### 7.3 Behaviour that is missing

- **U1 Real progress and resume.** Job id plus staged progress; keep the session id in `sessionStorage` so a refresh does not lose the take.
- **U2 Microphone states.** Permission denied, no device, unsupported browser, insecure origin: each needs its own message and the upload fallback. Today a failed mic shows `alert()` boxes.
- **U3 Ask only when worth it.** Today a clean hum always yields 3 questions. Ask zero when the ambiguity is below a declared floor, say so ("Nothing unclear - nice take"), and cap pitch questions to those repair can act on (B1).
- **U4 Undo and start over** at every step; "Delete my recording" visible on every screen once audio exists.
- **U5 Error handling.** Replace `alert()` and raw error strings with inline, actionable messages; map server errors to plain language.
- **U6 Accessibility.** `aria-live` for verdict and progress, focus moved to the new heading on each step, documented keyboard shortcuts for cards, text alternative for every audio finding, `prefers-reduced-motion`, contrast audit (dark-only today; add a light theme), touch targets at least 44 px. Only **one** `@media` rule exists in `style.css`; the layout is not designed for phones, and most singers record on a phone.
- **U7 Visual consistency.** Reuse Harmony Lab's tokens and layout (sidebar, mint/peach palette) so Component 1 is recognisably the same product, not a separate site.

### 7.4 How it should sit in the full system (owner decision, touches teammates' code)

Recommended: Component 1 becomes the **front door**: record or upload, then the check and confirm steps, then "Continue" hands `accepted.wav` (and the sidecar when adopted) into Harmony Lab's pipeline. The dataset library becomes "try an example". Embed it as a stage page or an iframe-free route inside `pp1_demo/web`, calling the Component 1 API, not the old subprocess export. This changes `pp1_demo/adapters/bpdr.py` and the orchestrator, so it needs the owner's merge decision and teammates' agreement. Alternative if integration time is short: keep Component 1 standalone for the panel and present the hand-off as a contract demo.

## 8. Remaining work, prioritised

**P0, before the panel (about 3-4 days):**
1. Fix B1-B6 and add tests for each (centre-answer outcome, revert status, 422 on bad input, size cap, answer validation, `not_asked` state).
2. Rewrite the UI/research strings in section 5.1; remove the +0.08 trust boost; relabel or hide trust.
3. Run the analysis off the event loop (B7) and show real stages; queue instead of 409 (B8).
4. Declare dependencies (`starlette`, `uvicorn`, `torch`, `python-multipart`), pin them, and verify a clean-venv install and one-command launch.
5. Explain or drop the `frame_only` all-7.48 row; fix `$L_B$`; verify the BERT-APC citation.
6. Measure wrongly-accepted bad inputs (or confirm it exists), and 30+ timing runs for median and 95th percentile.
7. Decide and state the Harmony Lab relationship (section 6). If not integrating, say plainly that the live system runs the older export.
8. Update the claims ledger text and the thesis wording: AIC framing needs supervisor approval (brief section 9, item 1).
9. Drive the real browser flow (mic, cards, keys, review, delete, a phone-sized window) and fix what breaks.

**P1, before any external user (weeks, mostly outside code):**
10. Ethics approval, consent text, data-handling policy, a privacy notice that is true for the hosting.
11. Hosting: container, HTTPS, auth or invite code, rate limits, upload caps, timed purge, logging and error monitoring, backups of nothing sensitive.
12. The 4-step product UI (section 7), phone layout, accessibility audit, light theme.
13. Teammate adoption: Vishwa on `confirmed_boundary` and frame-length 2048; Pasan on whether trust helps.
14. Open research items: R-1, R-2, R-4, calibrate or remove `trust_curve`, held-out confirmation (owner approval), human pilot.

**P2, later:** speech-to-melody mode (outside the claim), Sinhala/Tamil copy, analytics (consented), model/version display, CI.

## 9. Recommended release path

1. **Panel (now):** local demo, P0 done, claims reframed, research view separate.
2. **Supervised pilot:** after ethics approval, a small invited group, consent captured, logs kept as research evidence.
3. **Public:** only after P1 is complete and the pilot shows the flow helps. Treat "public" as a later milestone, not a deadline for 11 Dec.

## 10. Decisions only the owner or supervisors can make

1. Adopt "Active Intent Confirmation" as the headline, with the BPDR result reported as the honest negative (supervisors).
2. Whether Component 1's new flow replaces the dataset-library front door in Harmony Lab (owner plus teammates).
3. Merge `origin/main` into this branch, and the `Praveen` junction/rename (owner).
4. Ethics submission and the meaning of "public" (institution).
5. Open the held-out confirmatory run (owner plus supervisors).

## 11. Honest limits of this evaluation

Single machine, single user, six runs for timing, no real-browser walkthrough, no human listeners, development data only. The bugs in section 4.1 were each reproduced against the live service on 29 Nov 2026; the research numbers in section 5.2 come from the saved result files and brief, not re-run.

---

## 12. Addendum (29 Nov 2026, later): standalone panel build

Decision taken by the owner: build the production UI **standalone for the panel first** (not yet inside Harmony Lab). Everything below was done in `BPDR_Workspace/` and is **uncommitted**.

### 12.1 What changed [V = verified this session]

| Item | Status | How verified |
|---|---|---|
| B1 centre answer no-op | **Fixed.** A pitch question is asked only for spans that repair can change (`_actionable_candidates` in `web/app.py`; research evaluation code untouched). | Test `test_every_centre_question_can_actually_change_the_audio`; browser run applied a 35 c nudge and showed a rolled-back one with a reason. |
| B2 stale status | **Fixed.** Status recomputed on every repair call. | Test `test_delivered_status_always_matches_delivered_audio` (also checks the hash equals `prepared.wav`). |
| B3 500 on bad input | **Fixed.** 422 with a message for `k`, `strategy`, `intent`, `time_range`, span ids. | Test. |
| B4 no upload cap | **Fixed.** 25 MB cap (413), checked from Content-Length first. Room check 4 MB. | Test. |
| B5 unvalidated answers | **Fixed.** Only issued qids, known choices, once each; timestamps are server-side. | Test. |
| B6 overstated confirmation | **Fixed.** New states `not_asked` and `accepted_overall`; `confirmed_as_sung` appears only after a real answer. State legend added to the hand-off. Each centred span records `edit_outcome` (`applied`, `rolled_back_by_check`, `reverted_by_singer`). | Tests; browser run showed the states in the receipt. |
| B7 server freeze | **Fixed.** Heavy work runs in a worker thread; progress at `GET /api/sessions/{id}/job` with real stage names. | Health requests during a 19.5 s phrase: 28 requests, max latency **0.48 s** (was 4.6 s). |
| B8 409 on a second user | **Fixed.** Jobs queue (up to 180 s) and the UI shows "waiting". | Two concurrent analyses both succeeded (16 s total). |
| Other hardening | Absolute server paths removed from every response (verdict, analyze, hand-off, questions) and from the downloadable `sidecar.json` (scrubbed at analyze time); only `*.wav` and `prepared/sidecar.json` are downloadable, so `session.json` is blocked; upload errors no longer quote server paths; analysis errors are generic in the browser and logged on the server; security headers and a CSP; timed purge every 15 min (was start-up only). | Test `test_no_route_exposes_machine_paths_or_private_files` checks the workspace folder and the user's home folder on each route. |
| **Question policy identity** | The deployed question set is the research policy plus a product filter (`actionable_pitch_v1`, B1). The receipt and hand-off now show both, with `evaluated_with_product_filter: false`. **The simulated evaluation behind `/research` (curves, the 19.6% harm figure) used the unfiltered set and was not re-run with the filter.** The claims ledger says so. | Test `test_question_policy_is_identified_with_its_product_filter`. |
| Dependencies | `starlette`, `uvicorn`, `python-multipart` added to `pyproject.toml`. **`uv.lock` is not regenerated** (offline resolve failed). Run `uv lock` once online. A clean-venv install is still untested. | Not verified. |
| New UI | `web/index.html`, `style.css`, `app.js`: 4 steps (Sing, Check, Is this your tune?, Ready), plain language, light and dark themes, phone layout, real progress, ribbon with moving playhead, keyboard shortcuts for cards, review of every nudge, delete everywhere. Research text moved to `/research` (`research.css`). | Playwright with Microsoft Edge, desktop 1180 px and phone 390 px: real microphone path through the AudioWorklet (fake capture device), upload, example, analyze, play, scrub, answer by key, review, ready, reload-resume, delete, denied microphone, garbage file. **No console errors and no failed requests.** axe-core: 0 violations on all five scanned states on phone; desktop findings (heading level, scrollable region) were fixed afterwards and re-checked on phone. |
| Research view wording | "Disentangled" removed; the four-view table is labelled as the original hypothesis (honest negative) with a reading note; plain-text L_B/L_D; BERT-APC cited by arXiv id. | Test asserts no "Disentangled" on either page. |
| Tests | Full suite run at the time of the first UI build: **108 tests OK** (was 99); two new tests were added afterwards (path leaks, policy identity) and the B1/B2 tests were made non-vacuous; final count in the reply. Command, `PYTHONPATH=source python -m unittest discover -s tests`. New file `tests/test_web_production.py`. | Run. |

### 12.2 What is still not done or not verified

- **Real microphone on a real device.** The microphone path was exercised with Chromium's fake capture device. In headless Edge the audio clock ran at about 70% of wall time, so I could not judge real-time behaviour; the timer now counts captured audio so the 20 s cap is exact. Test on a phone and a laptop microphone before the panel.
- **Browsers other than Edge/Chromium**, Safari on iOS in particular (AudioWorklet and autoplay rules), and a screen reader. axe finds automatable issues only.
- **Listening tests of the A/B clips** by a person: whether 25-35 c nudges are audible and the questions are understood is untested. Simulated listeners only.
- **Harmony Lab integration.** Unchanged. `pp1_demo` still runs the earlier learned-repair path; this UI is not wired into it (owner and teammates' decision).
- **Hosting items**: HTTPS, authentication or invite code, rate limiting beyond the single job queue, request logging, a privacy notice that is true for the host. The welcome text says "stored only on the computer running this demo"; that is only true for a local demo.
- **Ethics approval** and any real-user data collection: untouched.
- **Research claims**: unchanged. Still development evidence; the trust values are hand-set and labelled as such in the UI.
- **Time to check**: 5-9 s for a 5 s phrase in the browser run and 6-8 s for a 19.5 s phrase through the API. Not a 95th-percentile measurement.
- **Public wording on Screen 3**: "What we heard" is a synthesised preview; the caption states the next stage uses the recording, not the preview.

### 12.3 How to run it

`.\Run-Component1.ps1` from `BPDR_Workspace` (opens `http://127.0.0.1:8505`). Panel view: `/research`.
