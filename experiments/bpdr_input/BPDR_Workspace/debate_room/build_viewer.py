"""Build standalone zero-dependency VIEWER.html from debate_room/ledger.json, transcript/*.md, and forensic_metrics.json."""
import html
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).parent
TX = ROOT / "transcript"
LEDGER = ROOT / "ledger.json"
METRICS = ROOT / "forensic_metrics.json"


def parse_turns():
    turns = []
    for f in sorted(TX.glob("*.md")):
        raw = f.read_text("utf-8")
        m = re.match(r"---\n(.*?)\n---\n\n(.*)", raw, re.S)
        if not m:
            continue
        meta = dict(line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line)
        turns.append({"file": f.name, "meta": meta, "body": m.group(2).strip()})
    return turns


def main():
    ledger = json.loads(LEDGER.read_text("utf-8"))
    metrics = json.loads(METRICS.read_text("utf-8")) if METRICS.exists() else {}
    turns = parse_turns()

    data_json = json.dumps({"issues": ledger.get("issues", []), "turns": turns, "metrics": metrics}, ensure_ascii=False)
    # Escape </script> safely
    data_json = data_json.replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BPDR / Component 1 — Multi-Agent Research Debate &amp; Attributed Ledger</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9;
    --border: #334155; --accent: #38bdf8;
    --owner: #f59e0b; --a: #10b981; --b: #a855f7; --c: #38bdf8;
    --crit: #ef4444; --maj: #f97316; --min: #eab308; --res: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
  header {{ padding: 1.5rem 2rem; border-bottom: 1px solid var(--border); background: #0b1220; }}
  header h1 {{ margin: 0 0 0.4rem; font-size: 1.35rem; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.92rem; }}
  main {{ max-width: 1200px; margin: 0 auto; padding: 1.5rem; display: grid; gap: 1.5rem; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.2rem; }}
  .stat-val {{ font-size: 1.7rem; font-weight: 700; }}
  .stat-lbl {{ color: var(--muted); font-size: 0.85rem; }}
  .badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; color: #0b1220; }}
  .b-OWNER {{ background: var(--owner); }}
  .b-A {{ background: var(--a); }}
  .b-B {{ background: var(--b); color: #fff; }}
  .b-C {{ background: var(--c); }}
  .b-critical {{ background: var(--crit); color: #fff; }}
  .b-major {{ background: var(--maj); }}
  .b-minor {{ background: var(--min); }}
  .b-resolved {{ background: var(--res); }}
  .b-open {{ background: #64748b; color: #fff; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.9rem; }}
  button, select {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 0.4rem 0.75rem; cursor: pointer; font-size: 0.85rem; }}
  button.active {{ border-color: var(--accent); color: var(--accent); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ text-align: left; padding: 0.6rem 0.5rem; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .turn {{ border-left: 4px solid var(--border); padding-left: 1rem; margin-bottom: 1.2rem; }}
  .turn.author-A {{ border-color: var(--a); }}
  .turn.author-B {{ border-color: var(--b); }}
  .turn.author-C {{ border-color: var(--c); }}
  .turn.author-OWNER {{ border-color: var(--owner); }}
  .turn-head {{ display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; margin-bottom: 0.4rem; }}
  .turn-body {{ white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.83rem; background: #0b1220; padding: 0.85rem; border-radius: 8px; overflow-x: auto; }}
  .q-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
  .q-card h3 {{ margin: 0 0 0.5rem; font-size: 1rem; color: var(--accent); }}
  .q-card ul {{ margin: 0; padding-left: 1.15rem; font-size: 0.88rem; }}
  code {{ background: #0b1220; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.84rem; }}
</style>
</head>
<body>
<header>
  <h1>Debate Room — Component 1 (J26-DS-339) Attributed Research Evaluation &amp; Phase 2 Plan</h1>
  <p>Participants: <span class="badge b-OWNER">OWNER (Praveen)</span> <span class="badge b-A">Agent A (Claude Sonnet 5.5)</span> <span class="badge b-B">Agent B (Sub-Reviewer)</span> <span class="badge b-C">Agent C (Antigravity / Gemini)</span></p>
</header>
<main>
  <section class="grid-4" id="stats"></section>

  <section class="card">
    <h2 style="margin-top:0">6 Owner Questions — Attributed Synthesis</h2>
    <div class="q-grid">
      <div class="card q-card">
        <h3>1. What Is Proper / Sound?</h3>
        <ul>
          <li><b>Candidate R2 Negative Result</b> [A, B, C]: 12/12 healthy weight-matched fits (`1.5855x`), `frame_only` beats `bpdr` (`18.747 c` vs `18.997 c`). Leakage-free (`I-25` resolved), with `±25 c` synthetic caveat until `R-4`. Fulfils Proposal §1.3 &amp; Obj 3.</li>
          <li><b>Confound Isolation</b> [A, B, C]: Withdrew `+110%`; `4096->2048` (`~88%` of pYIN-PESTO gap) verified `[V]`; `peak=0.95` `[R]`.</li>
          <li><b>Pipeline Gain Over PESTO</b> [A, B, C]: `+0.1446` Note F1 (indicative `~83%` of `A1-vs-A2` ceiling `0.7624`). Leave-`S29+S1`-out (`+0.1440`, `I-13`); heuristic plateau `0.596–0.605` (`I-26`).</li>
          <li><b>Web Hardening &amp; Gate</b> [A, B]: 8 P0 bugs fixed (`10/10` web tests `[V]`; `0/96` wrong-reject `[R]`, false-accept unmeasured).</li>
        </ul>
      </div>
      <div class="card q-card">
        <h3>2. What Is Bad / Invalid?</h3>
        <ul>
          <li><b>Target-Leaked &amp; Sabotaged 4-View BPDR</b> [C, verified A | <code>I-18</code>]: `ref_anchor_cents` leaked in train+eval (`7.48 c`); `gate_open_pen*4.0` sabotaged `augmentation_only` (`39.86 c`); contaminated `REPAIR_RESIDUAL_CENTS=7.47`.</li>
          <li><b>Story/Viva Violates Ledger</b> [C, verified A | <code>I-19</code>]: Nov 28 Story PDF/MD calls BPDR "disentangled", touts `39.86->9.28 c`, shows stale 8-screen UI.</li>
          <li><b>0.631 Selected on Dev + Underpowered</b> [B, C, A | <code>I-06, I-07, I-16</code>]: ~80% is heuristic edges + median rule; `FastTNet` clean increment (`+0.029`) needs `G=79` clusters (`MDE=0.0710`), HumTrans has 10 total.</li>
          <li><b>Simulated-Only AIC + Scoring Drift</b> [A, B, C | <code>I-08, I-09, I-20</code>]: `19.6%` noisy edit rate; `A1`-only vs `mean(A1,A2)` asymmetry (`0.6185` vs `0.6307`); binary `EIG` = `lowest_confidence`.</li>
        </ul>
      </div>
      <div class="card q-card">
        <h3>3. Is It Research &amp; Is There Novelty?</h3>
        <ul>
          <li><b>Is it research?</b> Negative half (<code>Candidate R2</code>): <b>YES</b> (Proposal pp. 14, 40). 4-view BPDR benchmark: <b>NO</b> (<code>I-18</code>). <code>AIC v0.2</code>: <b>Exploratory design</b> until ethics-gated <code>W7</code> human pilot (Feb–Mar 2027).</li>
          <li><b>Prior art verified</b> [B, C | <code>I-11, I-21</code>]: <code>BERT-APC</code> (Kim et al., Nov 2025, <code>arXiv:2511.20006</code>), <code>Basic Pitch</code> (2022), <code>Tony</code> (2015), <code>Valero-Mas</code> (2017), <code>Nakano et al.</code> (ACM IUI).</li>
          <li><b>Surviving novelty:</b> Empirical negative control (`R2`) + confound map + budgeted (`K<=3`) calibrated A/B AIC integration with post-render rollback (conditional on pilot).</li>
        </ul>
      </div>
      <div class="card q-card">
        <h3>4. How We Solve It (10-Step Roadmap)</h3>
        <ul>
          <li><b>Quarantine `I-18`</b> &amp; remove `7.47 c` from `evaluate_aic_dev.py:42`.</li>
          <li><b>Sync Story/README</b> from JSON; purge "Disentangled"; fix Proposal Table 6 &amp; Ref `[1]`.</li>
          <li><b>Retire clean `FastTNet` increment</b> (`G=79` needed); keep `HumTrans M03–M05` sealed until Jan 2027 freeze.</li>
          <li><b>Upgrade `AIC v0.3`</b>: symmetric `mean(A1,A2)`, true Expected VoI, `actionable_pitch_v1`, strip note names (`FR4`), `R-4` real-WAV + Parselmouth vs librosa benchmark.</li>
          <li><b>External Agent Challenge:</b> Reply via <code>debate.py post --as A --round 9 --reply-to 11</code>.</li>
        </ul>
      </div>
    </div>
  </section>

  <section class="card">
    <h2 style="margin-top:0">Phase 2 Joint Action Plan (<code>I-27</code>, Rounds 13–14, Turns 24–44 — Unanimous A, B, C)</h2>
    <div class="q-grid">
      <div class="card q-card">
        <h3>1. Publication Strategy (<code>D3, D5, D7</code>)</h3>
        <ul>
          <li><b>Thesis First (Apr 2027) -&gt; Preprint -&gt; Venue Feb–Mar 2027</b> [B, conceded A, C]: Official 2027 CFPs (ISMIR/SMC) &amp; TISMIR rolling policy are unverified; thesis does not depend on journal acceptance.</li>
          <li><b>Paper 1 (Evaluation &amp; Measurement):</b> <code>P1</code> (<code>R2</code> negative, <i>"no benefit &gt;~3 c detected"</i>, paired harm), <code>P3</code> (20 ms mel-flux + median baseline, <code>4096-&gt;2048</code>), <code>P4</code> (static/automated checks, labelled <i>"unvalidated by human listeners"</i>).</li>
          <li><b>Paper 2 (Deferred):</b> <code>P2</code> &amp; <code>P5</code> (AIC novice pilot) deferred until ethics resumes; no novelty claim for <code>P5</code> in abstracts before pilot.</li>
        </ul>
      </div>
      <div class="card q-card">
        <h3>2. Experiment &amp; Power Plan (<code>D1, D2, 11a</code>)</h3>
        <ul>
          <li><b>Logged Deviation (Proposal p. 16):</b> With ethics parked (Turn 35), public-data <code>W3</code> replaces participant study (Owner notifies supervisors). Human-rater steps (listening, 2nd annotator, pilot margin) not executed.</li>
          <li><b>Public Strata:</b> <b>Vocadito</b> (<code>15</code> non-training / <code>9</code> pristine singers) + <b>VocalSet</b> (<code>20</code> CC-BY-4.0 singers) with dataset as stratum. Original VocalSet lacks note labels, so Note-F1 held-out is Vocadito alone (<code>&lt;25</code>, undetermined); VocalSet straight scales give dev natural-deviation + injection-realism check.</li>
          <li><b>Upper-80% Power:</b> <code>W3</code> <code>R2</code> (<code>G=17</code>, <code>SD_u80=5.205 c</code>) needs <b><code>N=26</code></b> (80% power, <code>&gt;=3 c</code>) / <b><code>29</code></b> (<code>±2 c</code> CI); Note-F1 equivalence needs <code>~110</code> (undetermined).</li>
        </ul>
      </div>
      <div class="card q-card">
        <h3>3. Application ("The Solution", <code>D4, D6, T44</code>)</h3>
        <ul>
          <li><b>Standalone Harmony Lab Contract (<code>D4</code>):</b> Keep Component 1 standalone at <code>/api/sessions/{{sid}}/handoff</code> (<code>0.2</code> today, <code>0.3</code> on branch). <b>Owner notifies teammates</b> not to cite legacy <code>pp1_demo/adapters/bpdr.py</code> (<code>bpdr_worker.py</code>) repair numbers.</li>
          <li><b>Slice 1 Done Locally (Turn 44, branch <code>app-fr4-voi-spec</code>, NO push):</b> Note names stripped (novice comprehension, FR4 itself not violated), <code>not_asked</code> <code>p_inflection=None</code> (<code>I-17</code>), schema <code>0.3</code> + tests.</li>
          <li><b>Next on Branch:</b> Freeze &amp; SHA-256 hash written <code>VoI</code> spec (<code>A-C2</code>) BEFORE adaptive <code>K=0..3</code> (<code>A-C1</code>); benchmark <code>Parselmouth</code> vs <code>librosa</code>, <code>p95</code> latency (<code>&gt;=30</code> runs), chant/false-accept tests.</li>
        </ul>
      </div>
      <div class="card q-card">
        <h3>4. Owner-Gated Actions (Praveen)</h3>
        <ul>
          <li><b>1.</b> Tell teammates not to cite old BPDR repair numbers from <code>bpdr_worker.py</code>.</li>
          <li><b>2.</b> Inform supervisors of the public-data deviation from Proposal p. 16.</li>
          <li><b>3.</b> Approve local branch merge (<code>app-fr4-voi-spec</code>, owner git identity, no push) &amp; deliverable edits (<code>README</code>, Story/Viva).</li>
          <li><b>4.</b> Verify CC-BY-4.0 / <code>Annotated-VocalSet</code> / <code>MIR-1K</code> permissions before any data release.</li>
          <li><b>5.</b> Choose Paper-1 venue in Feb–Mar 2027 &amp; decide if/when to reopen ethics.</li>
        </ul>
      </div>
    </div>
  </section>

  <section class="card">
    <h2 style="margin-top:0">Attributed Issue Ledger (<code>I-01</code>–<code>I-27</code>)</h2>
    <div class="controls">
      <select id="f-author"><option value="">All Authors</option><option>OWNER</option><option>A</option><option>B</option><option>C</option></select>
      <select id="f-sev"><option value="">All Severities</option><option>critical</option><option>major</option><option>minor</option></select>
      <select id="f-stat"><option value="">All Statuses</option><option>open</option><option>resolved</option></select>
    </div>
    <table>
      <thead><tr><th>ID</th><th>Sev</th><th>Cat</th><th>Title</th><th>Raised By</th><th>Wanted By</th><th>Status</th><th>Resolved / Agreed</th></tr></thead>
      <tbody id="ledger-body"></tbody>
    </table>
  </section>

  <section class="card">
    <h2 style="margin-top:0">Full Attributed Debate Transcript</h2>
    <div class="controls" id="turn-filters">
      <button class="active" data-a="">All Turns</button>
      <button data-a="OWNER">OWNER</button>
      <button data-a="A">Agent A</button>
      <button data-a="B">Agent B</button>
      <button data-a="C">Agent C</button>
    </div>
    <div id="transcript"></div>
  </section>
</main>
<script>
const DATA = {data_json};
const issues = DATA.issues, turns = DATA.turns;
const openCrit = issues.filter(i => i.status === 'open' && i.severity === 'critical').length;
const openMaj = issues.filter(i => i.status === 'open' && i.severity === 'major').length;
const closed = issues.filter(i => i.status !== 'open').length;
document.getElementById('stats').innerHTML = [
  ['Turns Logged', turns.length, 'Rounds 0–14 (OWNER, A, B, C)'],
  ['Total Issues', issues.length, `${{closed}} resolved, ${{issues.length - closed}} open`],
  ['Open Critical / Major', `${{openCrit}} / ${{openMaj}}`, 'Must resolve before thesis'],
  ['Human Ceiling (A1 vs A2)', '0.7624', 'Vocadito Note F1 (14 singers)']
].map(([l, v, s]) => `<div class="card"><div class="stat-lbl">${{l}}</div><div class="stat-val">${{v}}</div><div class="stat-lbl">${{s}}</div></div>`).join('');

function renderLedger() {{
  const fa = document.getElementById('f-author').value;
  const fs = document.getElementById('f-sev').value;
  const fst = document.getElementById('f-stat').value;
  const rows = issues.filter(i => (!fa || i.raised_by === fa) && (!fs || i.severity === fs) && (!fst || i.status === fst));
  document.getElementById('ledger-body').innerHTML = rows.map(i => `<tr>
    <td><b>${{i.id}}</b></td>
    <td><span class="badge b-${{i.severity}}">${{i.severity}}</span></td>
    <td><code>${{i.category}}</code></td>
    <td>${{i.title}}</td>
    <td><span class="badge b-${{i.raised_by}}">${{i.raised_by}}</span></td>
    <td><span class="badge b-${{i.requested_by}}">${{i.requested_by}}</span></td>
    <td><span class="badge b-${{i.status === 'open' ? 'open' : 'resolved'}}">${{i.status}}</span></td>
    <td style="font-size:0.8rem">${{i.resolution || '-'}} ${{i.agreed_by ? '(Agreed: '+i.agreed_by+')' : ''}}</td>
  </tr>`).join('');
}}
['f-author','f-sev','f-stat'].forEach(id => document.getElementById(id).addEventListener('change', renderLedger));
renderLedger();

let activeAuthor = '';
function renderTurns() {{
  const list = turns.filter(t => !activeAuthor || t.meta.author === activeAuthor);
  document.getElementById('transcript').innerHTML = list.map(t => {{
    const m = t.meta;
    return `<div class="turn author-${{m.author}}">
      <div class="turn-head">
        <span class="badge b-${{m.author}}">${{m.author}}</span>
        <b>Turn ${{m.turn}} (Round ${{m.round}})</b> — ${{m.author_name}}
        <code>${{m.type}}</code>
        <span style="color:var(--muted);font-size:0.8rem">reply_to: ${{m.reply_to}} | issue: ${{m.issue}} | ${{m.time}}</span>
      </div>
      <div class="turn-body">${{t.body.replace(/&/g,'&amp;').replace(/</g,'&lt;')}}</div>
    </div>`;
  }}).join('');
}}
document.querySelectorAll('#turn-filters button').forEach(btn => btn.addEventListener('click', () => {{
  document.querySelectorAll('#turn-filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeAuthor = btn.dataset.a;
  renderTurns();
}}));
renderTurns();
</script>
</body>
</html>"""
    (ROOT / "VIEWER.html").write_text(page, "utf-8")
    print("wrote VIEWER.html")


if __name__ == "__main__":
    main()
