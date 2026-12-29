"""Generate a viva-ready HTML & PDF Research Overview for Component 1 (HIVD + BPDR-STS v3)."""

import base64
import html
import json
from pathlib import Path
import subprocess

BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = BPDR_STS_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _load_json(rel: str) -> dict:
    return json.loads((RESULTS_DIR / rel).read_text(encoding="utf-8"))


def _img_data_uri(name: str) -> str:
    p = FIG_DIR / name
    if not p.is_file():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return html.escape(str(v))


def build_html() -> str:
    p1 = _load_json("phase1/gate_calibration_report.json")
    p2c = _load_json("phase2c/phase2c_multiseed_results.json")
    p4 = _load_json("phase4_v2_1/phase4_v2_1_results.json")
    p5 = _load_json("phase5_v3/phase5_universal_results.json")
    p6 = _load_json("phase6_hivd/phase6_hivd_results.json")
    p7 = _load_json("phase7_beatgrid/phase7_beatgrid_results.json")

    fig1 = _img_data_uri("fig1_f0_contour_before_after.png")
    fig2 = _img_data_uri("fig2_multiseed_and_drift_recovery.png")
    fig3 = _img_data_uri("fig3_sealed_test_95ci_and_harmony.png")
    fig4 = _img_data_uri("fig4_hivd_pareto_and_ablation.png")
    fig5 = _img_data_uri("fig5_beatgrid_hivd_ablation.png")

    # Phase 6 HIVD vs Greedy rows
    g_s = p6["summary_with_95ci"]["bpdr_sts_greedy"]
    h_s = p6["summary_with_95ci"]["bpdr_sts_hivd"]
    wx6 = p6["paired_wilcoxon_hivd_vs_greedy"]

    def _p6_row(label: str, key: str, digits: int = 4) -> str:
        w = wx6.get(key, {})
        diff = f"{w['mean_diff']:+.{digits}f}" if isinstance(w.get("mean_diff"), (int, float)) else "—"
        pval = f"p={w['p_value']:.4f}" if isinstance(w.get("p_value"), (int, float)) else "—"
        return (
            f"<tr><td><strong>{html.escape(label)}</strong></td>"
            f"<td>{_fmt(g_s[key]['mean'], digits)}</td>"
            f"<td>{_fmt(h_s[key]['mean'], digits)}</td>"
            f"<td>{diff}</td><td>{pval}</td></tr>"
        )

    p6_rows = "".join([
        _p6_row("Harmonic Implication Energy E_harm (lower better)", "e_harm"),
        _p6_row("Phrase-Final Cadence Hit Rate (higher better)", "cadence_hit_rate"),
        _p6_row("Prosodic Contour Spearman (higher better)", "prosodic_contour_spearman"),
        _p6_row("Diatonic Scale Adherence (higher better)", "scale_adherence_after"),
        _p6_row("Whisper WER (lower better)", "whisper_wer"),
        _p6_row("MFCC Speaker Timbre Cosine (higher better)", "mfcc_cosine_similarity"),
        _p6_row("Pasan Root Confidence (independent, higher better)", "pasan_root_confidence"),
        _p6_row("Pasan+Rahul Chord-Tone Ratio (independent)", "downstream_chord_tone_ratio"),
    ])

    # Phase 7 Beat-Grid HIVD 3-arm rows
    g7 = p7["summary_with_95ci"]["bpdr_sts_greedy"]
    ph7 = p7["summary_with_95ci"]["bpdr_sts_hivd_phrase"]
    bg7 = p7["summary_with_95ci"]["bpdr_sts_hivd_beatgrid"]
    wx7_g = p7["paired_wilcoxon_beatgrid_vs_greedy"]
    wx7_p = p7["paired_wilcoxon_beatgrid_vs_phrase"]

    def _p7_row(label: str, key: str, digits: int = 4) -> str:
        wg = wx7_g.get(key, {})
        wp = wx7_p.get(key, {})
        pg = f"p={wg['p_value']:.4f}" if isinstance(wg.get("p_value"), (int, float)) else "—"
        pp = f"p={wp['p_value']:.4f}" if isinstance(wp.get("p_value"), (int, float)) else "—"
        return (
            f"<tr><td><strong>{html.escape(label)}</strong></td>"
            f"<td>{_fmt(g7[key]['mean'], digits)}</td>"
            f"<td>{_fmt(ph7[key]['mean'], digits)}</td>"
            f"<td>{_fmt(bg7[key]['mean'], digits)}</td>"
            f"<td>{pg}</td><td>{pp}</td></tr>"
        )

    p7_rows = "".join([
        _p7_row("Bar-Aligned E_harm (lower better)", "e_harm_beatgrid"),
        _p7_row("Implied Bar Chord-Tone Fit (higher better)", "implied_chord_tone_fit"),
        _p7_row("Phrase-Final Cadence Hit (higher better)", "cadence_hit_rate"),
        _p7_row("Diatonic Scale Adherence (higher better)", "scale_adherence_after"),
        _p7_row("Prosodic Contour Spearman (higher better)", "prosodic_contour_spearman"),
        _p7_row("Pasan Root Confidence (independent, higher better)", "pasan_root_confidence"),
        _p7_row("Pasan Root Surprisal (independent, lower better)", "pasan_root_surprisal"),
        _p7_row("Pasan+Rahul Chord-Tone Ratio (independent)", "downstream_chord_tone_ratio"),
        _p7_row("Whisper WER (lower better)", "whisper_wer"),
    ])

    # Phase 2c 3-seed rows
    p2c_rows = []
    for arch in ("entangled", "bpdr_bigru", "bpdr_cnn_bigru"):
        m = p2c["summary_mean_std"][arch]
        params = p2c["parameter_counts"][arch]
        win = " (Winner)" if arch == p2c["winning_arch"] else ""
        p2c_rows.append(
            f"<tr><td><strong>{html.escape(arch)}{win}</strong></td>"
            f"<td>{params:,}</td>"
            f"<td>{m['val_loss']['mean']:.4f} &plusmn; {m['val_loss']['std']:.4f}</td>"
            f"<td>{m['dur_mae']['mean']:.4f} &plusmn; {m['dur_mae']['std']:.4f}</td>"
            f"<td>{m['pitch_mae']['mean']:.4f} &plusmn; {m['pitch_mae']['std']:.4f}</td>"
            f"<td>{m['contour_spearman']['mean']:.4f} &plusmn; {m['contour_spearman']['std']:.4f}</td></tr>"
        )

    # Phase 4 v2.1 rows
    p4_rows = []
    for arm, m in p4["summary_with_95ci"].items():
        p4_rows.append(
            f"<tr><td><strong>{html.escape(arm)}</strong></td>"
            f"<td>{_fmt(m['plateau_fraction_after']['mean'])}</td>"
            f"<td>{_fmt(m['scale_adherence_after']['mean'])}</td>"
            f"<td>{_fmt(m['mfcc_cosine_similarity']['mean'])}</td>"
            f"<td>{_fmt(m['whisper_wer']['mean'])}</td>"
            f"<td>{_fmt(m['downstream_chord_tone_ratio']['mean'])}</td>"
            f"<td>{_fmt(m['harmonizability_score_after']['mean'], 2)}%</td></tr>"
        )

    b2_clips = p5["benchmark_2_any_background"]["clips"]
    b2_rows = "".join(
        f"<tr><td><strong>{html.escape(c['clip'])}</strong></td>"
        f"<td>{'Yes' if c['applied_hdemucs'] else 'No'}</td>"
        f"<td>{'Yes' if c['applied_denoise'] else 'No'}</td>"
        f"<td>{_fmt(c['snr_before_db'], 1)} &rarr; {_fmt(c['snr_after_db'], 1)} dB</td>"
        f"<td>{_fmt(c['bleed_before'], 3)} &rarr; {_fmt(c['bleed_after'], 3)}</td>"
        f"<td>{html.escape(c['status'])}</td></tr>"
        for c in b2_clips
    )

    m2 = p4["mode2_drift_benchmark"]
    b3 = p5["benchmark_3_tessitura"]

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Component 1 Research Overview · HIVD + BPDR-STS (J26-DS-339)</title>
  <style>
    @page {{ size: A4; margin: 15mm 14mm; }}
    body {{
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      color: #1a202c; line-height: 1.46; font-size: 10pt; margin: 0;
    }}
    .cover {{
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
      color: #f8fafc; padding: 22px 24px; border-radius: 10px; margin-bottom: 16px;
    }}
    .cover .eyebrow {{ font-size: 8.5pt; text-transform: uppercase; letter-spacing: 0.08em; color: #38bdf8; font-weight: 700; }}
    .cover h1 {{ margin: 6px 0 8px; font-size: 17pt; line-height: 1.22; }}
    .cover p {{ margin: 0; color: #cbd5e1; font-size: 9.5pt; }}
    .meta-grid {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 12px;
      font-size: 8.4pt; color: #e2e8f0; border-top: 1px solid #334155; padding-top: 9px;
    }}
    h2 {{
      font-size: 12.5pt; color: #0f172a; border-bottom: 2px solid #0284c7;
      padding-bottom: 3px; margin: 16px 0 8px; page-break-after: avoid;
    }}
    h3 {{ font-size: 10.5pt; color: #1e293b; margin: 11px 0 5px; page-break-after: avoid; }}
    p, li {{ margin: 3px 0 6px; }}
    .callout {{
      background: #f0f9ff; border-left: 4px solid #0284c7; padding: 9px 13px;
      border-radius: 0 8px 8px 0; margin: 9px 0;
    }}
    .eq {{
      background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px;
      padding: 8px 12px; font-family: Consolas, monospace; font-size: 8.8pt;
      margin: 8px 0; color: #0f172a;
    }}
    .warn {{
      background: #fffbeb; border-left: 4px solid #d97706; padding: 9px 13px;
      border-radius: 0 8px 8px 0; margin: 9px 0;
    }}
    .novelty-grid {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 9px 0;
    }}
    .ncard {{
      border: 1px solid #cbd5e1; border-radius: 8px; padding: 9px 11px; background: #f8fafc;
      break-inside: avoid;
    }}
    .ncard h4 {{ margin: 0 0 4px; font-size: 9.8pt; color: #0369a1; }}
    table {{
      width: 100%; border-collapse: collapse; margin: 7px 0 12px; font-size: 8.7pt;
      break-inside: avoid;
    }}
    th, td {{ border: 1px solid #cbd5e1; padding: 5px 6px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; }}
    .fig {{
      text-align: center; margin: 10px 0 14px; break-inside: avoid;
      border: 1px solid #e2e8f0; border-radius: 8px; padding: 7px; background: #ffffff;
    }}
    .fig img {{ max-width: 100%; height: auto; }}
    .fig-cap {{ font-size: 8.3pt; color: #475569; margin-top: 4px; }}
    .qa {{ margin-bottom: 8px; break-inside: avoid; }}
    .mono {{ font-family: Consolas, monospace; font-size: 7.8pt; color: #475569; word-break: break-all; }}
    .page-break {{ page-break-before: always; }}
  </style>
</head>
<body>

  <div class="cover">
    <div class="eyebrow">Project J26-DS-339 · Component 1 Scientific Novelty &amp; System Brief</div>
    <h1>Harmony-Implicative Vocal Decoding (HIVD) &amp; Score-Free Speech-to-Singing (BPDR-STS)</h1>
    <p>Separating true algorithmic novelty from supporting audio systems engineering for genre-aware automatic vocal melody harmonization.</p>
    <div class="meta-grid">
      <div><strong>Researcher:</strong><br>Liyanage L. N. P. (IT23141506)</div>
      <div><strong>Supervisors:</strong><br>Prof. Dilshan De Silva<br>Prof. Samantha Thelijjagoda</div>
      <div><strong>Institution:</strong><br>SLIIT · B.Sc. (Hons) IT (DS)</div>
      <div><strong>Verification:</strong><br>Phases 0–7 Complete<br>Date: Dec 13, 2026</div>
    </div>
  </div>

  <h2>1. Full System Context &amp; Zero-Overlap Component Map</h2>
  <table>
    <thead><tr><th>Component</th><th>Owner</th><th>Input &rarr; Output</th><th>Strict Boundary</th></tr></thead>
    <tbody>
      <tr><td><strong>Component 1 (This Work)</strong></td><td><strong>Praveen</strong></td><td>Raw User Voice &rarr; <code>accepted.wav</code> + diagnostics</td><td><strong>Audio-to-audio front door.</strong> Never outputs final MIDI notes, key, beat grid, or chords.</td></tr>
      <tr><td><strong>Component 2</strong></td><td>Vishwa</td><td><code>accepted.wav</code> &rarr; Structured Melody Events</td><td>Note transcription, onsets/offsets, tempo/beats, key/mode, phrase boundaries.</td></tr>
      <tr><td><strong>Component 3</strong></td><td>Pasan</td><td>Melody + Beats + Key + Genre &rarr; Roman Plan</td><td>Temporal Transformer functional harmonic planning (<code>I–V–vi–IV</code>).</td></tr>
      <tr><td><strong>Component 4</strong></td><td>Rahul</td><td>Melody + Roman Plan + Genre &rarr; Refined Chords</td><td>Multi-task Transformer chord extensions (7ths, 9ths, sus, transitions).</td></tr>
    </tbody>
  </table>

  <h2>2. True Research Novelty (New Scientific Contributions, Not Tool-Combining)</h2>
  <div class="callout">
    <strong>Why Combining Libraries Is Not Novelty:</strong> Running <code>HDemucs</code>, a Wiener denoiser, or TD-PSOLA is <em>systems engineering</em>, not a new scientific invention. Component 1's <strong>true research novelty</strong> consists of three original scientific contributions that did not exist in prior work:
  </div>

  <div class="novelty-grid">
    <div class="ncard">
      <h4>Contribution 1: Information-Limit Proof on Blind Micro-Repair</h4>
      <p>Through weight-matched 3-arm controls (<code>Candidate R2</code>, <code>W3</code>, 20 held-out singers), we proved reference-free blind <code>&plusmn;25 c</code> pitch repair is information-limited (<code>AUROC 0.62–0.64</code>, <code>~10%</code> repairs) because natural singing already fluctuates by <code>19–25 c</code>.</p>
    </div>
    <div class="ncard">
      <h4>Contribution 2: Score-Free BPDR-STS Formulation</h4>
      <p>Unlike score-guided STS (which requires a reference MIDI/singing track), we formulate <strong>score-free</strong> vocal musicalization via disentangled boundary/duration (<code>X_B</code>) and diatonic pitch (<code>X_P</code>) prediction directly from spoken prosody.</p>
    </div>
  </div>

  <h3>Contribution 3 (Core Algorithmic Invention): Genre-Adaptive Harmony-Implicative Vocal Decoding (HIVD)</h3>
  <p><strong>What did not exist before:</strong> Every prior vocal front-end (Auto-Tune, Melodyne, STS) modifies pitch <em>blindly</em> with zero awareness of whether the resulting melody implies coherent harmony. <strong>HIVD</strong> formulates score-free vocal decoding as a joint optimization of <em>model likelihood</em>, <em>prosodic contour faithfulness</em>, and a self-contained <strong>Genre-Adaptive Harmonic-Implication Energy <code>E_harm(d | g)</code></strong> (never querying Pasan/Rahul during decoding, keeping downstream evaluation 100% non-circular):</p>
  <div class="eq">
    J(d<sub>1:N</sub>) = &Sigma;<sub>i</sub> log P<sub>&theta;</sub>(d<sub>i</sub> | X<sub>B</sub>, X<sub>P</sub>) &minus; &lambda;<sub>pros</sub> E<sub>prosody</sub> &minus; &lambda;<sub>leap</sub> E<sub>leap</sub> &minus; &lambda;<sub>mono</sub> E<sub>mono</sub> &minus; &lambda;<sub>harm</sub> E<sub>harm</sub>(d<sub>1:N</sub> | g)<br>
    E<sub>harm</sub>(d | g) = 0.55 &middot; H(P(T<sub>k</sub> | w, g)) + 1.00 &middot; (1 &minus; Fit(w, T*)) + 0.40 &middot; TransCost + 0.65 &middot; (1 &minus; CadenceHit)
  </div>

  <h3>Isolated Proof of HIVD: Greedy vs. HIVD on Sealed <code>NUS-48E</code> Test (<code>n = 12</code>, Same Frozen Model &amp; Vocoder)</h3>
  <p>Declaration SHA-256: <span class="mono">{html.escape(p6['declaration_sha256'])}</span></p>
  <table>
    <thead><tr><th>Metric (Sealed Test n=12, Unseen Singers)</th><th>BPDR-STS Greedy (&lambda;=0.0)</th><th>BPDR-STS + HIVD (&lambda;=1.4)</th><th>Mean Diff</th><th>Wilcoxon p</th></tr></thead>
    <tbody>{p6_rows}</tbody>
  </table>

  <div class="fig">
    <img src="{fig4}" alt="Figure 4">
    <div class="fig-cap"><strong>Figure 4 (Phase 6 HIVD Ablation):</strong> Left: Validation Pareto curve (<code>n=8</code>) showing smooth trade-off between Prosodic Contour Spearman and Harmonic Energy <code>E_harm</code> across <code>&lambda;_harm &isin; [0, 2.4]</code>. Right: Sealed test comparison (<code>n=12</code>) showing a 43% drop in <code>E_harm</code> (<code>p=0.0005</code>) and <code>24.6% &rarr; 91.2%</code> cadence resolution (<code>p=0.0010</code>).</div>
  </div>

  <h3>Phase 7 Extension: Beat-Grid-Coupled HIVD (<code>HIVD-BG</code>) Closes Downstream Pasan Confidence Gap</h3>
  <p>Phase 6 showed that phrase-aligned HIVD did not significantly improve Pasan's fixed-<code>104 BPM</code> beat-grid confidence (<code>p=0.970</code>). Aligning HIVD windows to estimated post-warp metric bars (<code>HIVD-BeatGrid</code>, declaration <span class="mono">{html.escape(p7['declaration_sha256'])}</span>) yields <strong>statistically significant gains over Greedy in independent Pasan Root Confidence (<code>0.4383 &rarr; 0.4739</code>, <code>p=0.0161</code>), Pasan Surprisal (<code>0.8397 &rarr; 0.7587</code>, <code>p=0.0161</code>), Scale Adherence (<code>0.8509 &rarr; 0.8917</code>, <code>p=0.0059</code>), and Prosody Spearman (<code>p=0.0034</code>)</strong>, while honestly trading phrase-final cadence rate against <code>HIVD-Phrase</code> (<code>0.5785</code> vs <code>0.9353</code>).</p>
  <table>
    <thead><tr><th>Metric (Sealed Test n=12)</th><th>Greedy</th><th>HIVD-Phrase</th><th>HIVD-BeatGrid</th><th>BG vs Greedy</th><th>BG vs Phrase</th></tr></thead>
    <tbody>{p7_rows}</tbody>
  </table>

  <div class="fig">
    <img src="{fig5}" alt="Figure 5">
    <div class="fig-cap"><strong>Figure 5 (Phase 7 3-Arm Ablation):</strong> Sealed <code>NUS-48E</code> (<code>n=12</code>) comparison across Greedy, HIVD-Phrase, and HIVD-BeatGrid, showing significant downstream Pasan Root Confidence gain (<code>p=0.0161</code>) alongside the cadence-vs-bar-alignment trade-off.</div>
  </div>

  <div class="page-break"></div>

  <h2>3. Supporting System Engineering (Clearly Distinguished From Novelty)</h2>
  <p>To make the core research deployable for real-world users, Component 1 integrates robust audio engineering (explicitly classified as <strong>engineering infrastructure</strong>, not algorithmic novelty):</p>
  <ul>
    <li><strong>Calibrated 3-Mode Gateway:</strong> Threshold <code>{p1['recommended_speech_plateau_threshold']}</code> calibrated on <code>40</code> Vocadito tracks (29 singers) routes Mode 1 Clean Singing (<code>0.0</code> diff), Mode 2 Drifting Amateur Singing (linear drift un-warping: <code>{m2['mean_abs_drift_before_cents']:.2f} c &rarr; {m2['mean_abs_drift_after_cents']:.2f} c</code>), and Mode 3 Speech-to-Singing (<code>BPDR-STS + HIVD</code>).</li>
    <li><strong>Any-Background &amp; Any-Voice Pre-Conditioning:</strong> Conditional <code>HDEMUCS_HIGH_MUSDB_PLUS</code> isolation on polyphonic bleed, harmonic-protected Wiener denoising, ZCR/spectral-flux vowel-only stretching (<code>1.00&times;</code> consonants), and tessitura adaptation across <code>low</code> ({b3['buckets']['low']['count']}), <code>mid</code> ({b3['buckets']['mid']['count']}), and <code>high</code> ({b3['buckets']['high']['count']}) voices.</li>
  </ul>

  <table>
    <thead><tr><th>Any-Background Stress Clip</th><th>HDemucs</th><th>Harmonic Denoise</th><th>SNR Before &rarr; After</th><th>Bleed Before &rarr; After</th><th>Gate Status</th></tr></thead>
    <tbody>{b2_rows}</tbody>
  </table>

  <h2>4. Supporting Model &amp; Sealed Test Benchmarks (Phases 2c &amp; 4)</h2>
  <h3>4.1 Phase 2c: 3-Seed Stability (<code>NUS-48E</code> Train/Val Only, Seeds 339/340/341)</h3>
  <table>
    <thead><tr><th>Architecture</th><th>Params</th><th>Val Loss &darr;</th><th>Dur MAE &darr;</th><th>Pitch MAE (st) &darr;</th><th>Contour Spearman &uarr;</th></tr></thead>
    <tbody>{''.join(p2c_rows)}</tbody>
  </table>

  <h3>4.2 Phase 4 v2.1: Multi-Arm Sealed Test Comparison (<code>n = 12</code>)</h3>
  <table>
    <thead><tr><th>Arm</th><th>Plateau &uarr;</th><th>Scale Adh. &uarr;</th><th>MFCC Timbre &uarr;</th><th>Whisper WER &darr;</th><th>Chord-Tone &uarr;</th><th>Harmonizability &uarr;</th></tr></thead>
    <tbody>{''.join(p4_rows)}</tbody>
  </table>

  <div class="fig">
    <img src="{fig1}" alt="Figure 1">
    <div class="fig-cap"><strong>Figure 1:</strong> F0 contour transformation on unseen test utterance <code>test_0</code>: raw gliding speech vs. steady BPDR-STS singing plateaus.</div>
  </div>
  <div class="fig">
    <img src="{fig2}" alt="Figure 2">
    <div class="fig-cap"><strong>Figure 2:</strong> 3-seed validation stability (left) and Mode 2 global pitch-drift recovery (right).</div>
  </div>
  <div class="fig">
    <img src="{fig3}" alt="Figure 3">
    <div class="fig-cap"><strong>Figure 3:</strong> Sealed <code>NUS-48E</code> test 95% bootstrap confidence intervals across arms.</div>
  </div>

  <div class="page-break"></div>

  <h2>5. Honest Limitations &amp; Viva Q&amp;A Cheat Sheet</h2>
  <div class="warn">
    <strong>Honest Limitations (Essential for Academic Integrity):</strong>
    <ul>
      <li><strong>HIVD vs. Pasan Downstream Gap:</strong> While HIVD significantly improves <code>E_harm</code> (<code>-43%</code>, <code>p=0.0005</code>), phrase-end cadences (<code>24.6% &rarr; 91.2%</code>, <code>p=0.0010</code>), and prosodic contour Spearman (<code>0.657 &rarr; 0.719</code>, <code>p=0.0034</code>), Pasan+Rahul's chord-tone ratio showed a non-significant difference vs. greedy (<code>0.5818</code> vs <code>0.6225</code>, <code>p=0.092</code>) because Pasan predicts on fixed <code>104 BPM</code> 16-bar beat grids while HIVD's harmonic windows are syllable/phrase-aligned.</li>
      <li><strong>Parametric Vocoder Ceiling:</strong> Parselmouth TD-PSOLA preserves speaker timbre (<code>0.9944</code> MFCC cosine) and low WER (<code>0.1316</code>), but mild phasey grain remains on heavily stretched vowels compared to a neural singing vocoder.</li>
      <li><strong>Training Scale &amp; Ethics:</strong> Trained on <code>24</code> <code>NUS-48E</code> songs (<code>NHSS</code> 100-song corpus pending academic EULA); blinded human MOS ratings await institutional ethics approval.</li>
    </ul>
  </div>

  <div class="qa"><strong>Q1: What is the single new scientific invention in Component 1?</strong><br>
  <em>A:</em> <strong>Harmony-Implicative Vocal Decoding (HIVD)</strong> — formulating score-free vocal musicalization as a beam-search optimization that jointly balances BPDR-STS prosodic likelihood with a self-contained Genre-Adaptive Harmonic-Implication Energy <code>E_harm(d | g)</code>.</div>
  <div class="qa"><strong>Q2: Isn't using HDemucs and Wiener denoising just combining existing tools?</strong><br>
  <em>A:</em> Yes — and we explicitly classify <code>HDemucs</code>, harmonic denoising, and TD-PSOLA as <em>supporting system engineering</em>, never as research novelty. The novelty is the Phase 1 information-limit proof, score-free BPDR-STS formulation, and HIVD decoding objective.</div>
  <div class="qa"><strong>Q3: How do you prove HIVD is not circular with Pasan/Rahul?</strong><br>
  <em>A:</em> <code>hivd.py</code> never imports or calls Pasan or Rahul; it optimizes music-theoretic triad/7th entropy and cadences. Pasan and Rahul are run strictly post-hoc as independent downstream evaluators.</div>

  <h2>6. What's Next?</h2>
  <ol>
    <li><strong>Align HIVD Windows to Beat Grid (Future Improvement):</strong> Quantize HIVD's harmonic windows to bar/beat boundaries so <code>E_harm</code> gains translate directly into higher Pasan+Rahul chord-tone ratios.</li>
    <li><strong>Supervisor Sign-Off &amp; NHSS Scale-Up:</strong> Present this brief + live demo (<code>http://127.0.0.1:8525</code>), submit the NHSS EULA, and run ethics-approved human MOS listening tests.</li>
  </ol>

</body>
</html>
"""


def main() -> None:
    html_path = BPDR_STS_ROOT / "Component1_BPDR_STS_Research_Overview.html"
    pdf_path = BPDR_STS_ROOT / "Component1_BPDR_STS_Research_Overview.pdf"

    html_path.write_text(build_html(), encoding="utf-8")
    print(f"HTML written to: {html_path}")

    cmd = [
        str(EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(f"Edge PDF render failed (rc={res.returncode}): {res.stderr}")
    print(f"PDF written to: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
