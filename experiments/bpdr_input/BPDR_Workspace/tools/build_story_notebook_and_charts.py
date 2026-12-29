"""Build and execute Component1_From_Zero_Visual_Story_Charts.ipynb and export HTML + 14 story PNGs.

Run from repository root with:
  PYTHONPATH=BPDR_Workspace\\source .\\.venv\\Scripts\\python.exe BPDR_Workspace\\tools\\build_story_notebook_and_charts.py
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parents[2]
WS = REPO_ROOT / "BPDR_Workspace"
DELIV = WS / "deliverables"
FIG_DIR = DELIV / "story_figures"
NB_PATH = DELIV / "Component1_From_Zero_Visual_Story_Charts.ipynb"
HTML_PATH = DELIV / "Component1_From_Zero_Visual_Story_Charts.html"


CELL_SETUP = dedent('''\
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec

# Ensure BPDR_Workspace/source is on sys.path
cwd = Path.cwd().resolve()
if (cwd / "BPDR_Workspace" / "source").is_dir():
    REPO_ROOT = cwd
elif (cwd / "source").is_dir() and cwd.name == "BPDR_Workspace":
    REPO_ROOT = cwd.parent
elif (cwd.parent / "source").is_dir() and cwd.parent.name == "BPDR_Workspace":
    REPO_ROOT = cwd.parent.parent
else:
    REPO_ROOT = Path(r"__REPO_ROOT__")

WS = REPO_ROOT / "BPDR_Workspace"
SRC = WS / "source"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DELIV = WS / "deliverables"
FIG_DIR = DELIV / "story_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Global cohesive visual style (200 DPI, slate/navy/teal/amber/crimson)
PAL = {
    "ink": "#0f172a",
    "muted": "#475569",
    "light_text": "#64748b",
    "bg": "#ffffff",
    "card": "#f8fafc",
    "border": "#cbd5e1",
    "navy": "#1e3a8a",
    "blue": "#2563eb",
    "sky": "#dbeafe",
    "teal": "#0d9488",
    "teal_soft": "#ccfbf1",
    "green": "#16a34a",
    "green_soft": "#dcfce7",
    "amber": "#d97706",
    "amber_soft": "#fef3c7",
    "red": "#dc2626",
    "red_soft": "#fee2e2",
    "purple": "#7c3aed",
    "purple_soft": "#ede9fe",
    "gray": "#94a3b8",
}

mpl.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": PAL["border"],
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": PAL["ink"],
    "axes.labelsize": 9.5,
    "axes.labelcolor": PAL["ink"],
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.color": PAL["muted"],
    "ytick.color": PAL["muted"],
    "font.family": "DejaVu Sans",
    "legend.fontsize": 8.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": PAL["border"],
})

def save_fig(fig, filename):
    out = FIG_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print(f"Saved {out.name} ({out.stat().st_size / 1024:.1f} KB)")
    return out

def add_box(ax, x, y, w, h, title="", body="", fc="#f8fafc", ec="#cbd5e1",
            title_color="#0f172a", body_color="#334155", title_size=9.5, body_size=8.2,
            lw=1.3, radius=0.02, align="center"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    cx = x + w / 2.0 if align == "center" else x + 0.02 * w
    ha = "center" if align == "center" else "left"
    if title and body:
        ax.text(cx, y + h * 0.68, title, ha=ha, va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=3)
        ax.text(cx, y + h * 0.30, body, ha=ha, va="center", fontsize=body_size,
                color=body_color, zorder=3, linespacing=1.28)
    elif title:
        ax.text(cx, y + h / 2.0, title, ha=ha, va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=3)
    return patch

def add_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.6, style="-|>", ms=12):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=ms, linewidth=lw, color=color, zorder=4
    )
    ax.add_patch(arr)
    return arr

print("Setup complete. FIG_DIR =", FIG_DIR)
''').replace("__REPO_ROOT__", str(REPO_ROOT))


CELL_LOAD_DATA = dedent('''\
def load_json(rel_path):
    p = WS / rel_path
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

aic_eval = load_json("deliverables/benchmarks/aic_dev_evaluation_v0.2.json")
bpdr_bench = load_json("deliverables/benchmarks/bpdr_multiview_repair_benchmark.json")
harmony_impact = load_json("deliverables/benchmarks/downstream_harmony_impact.json")
r2_ctrl = load_json("results/transformer_usability/2026-11-17_r2_weight_matched_control/results.json")
voc_clean = load_json("deliverables/benchmarks/studio_vocadito_benchmark_clean.json")
voc_noisy = load_json("deliverables/benchmarks/studio_vocadito_benchmark_noisy.json")

frame_ctrl = load_json("results/studio/evidence/frame_control.json")
pesto_vs_pyin = load_json("results/studio/evidence/pesto_vs_pyin.json")
validation_ev = load_json("results/studio/evidence/validation.json")
r1_acc = load_json("results/studio/evidence/r1_accuracy_headroom.json")
r1_base = load_json("results/studio/evidence/r1_baselines_498.json")
r1_span = load_json("results/studio/evidence/r1_span_median_shift.json")
v1_diag = load_json("results/studio/r1/v1_error_diagnostics.json")
e2e_fit = load_json("results/studio/r1/e2e_fit_results.json")

print(f"Loaded all JSONs: Vocadito windows={voc_clean['n_windows']} ({voc_clean['n_singers']} singers), "
      f"R2 healthy={r2_ctrl['fit_health']['healthy_fits']}/{r2_ctrl['fit_health']['total_fits']}, "
      f"Validation={validation_ev['status_counts']}")
''')


CELL_LIVE_INFERENCE = dedent('''\
import csv
import torch
import soundfile as sf
import scipy.signal as sig
torch.set_num_threads(1)
from bpdr_input.studio import evidence as E, boundary as B, repair_transformer as RT

def _mel_filterbank_np(sr=22050, n_fft=1024, n_mels=64, fmin=0.0, fmax=None):
    fmax = fmax or sr / 2.0
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_mels + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        if c > l:
            fb[i - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[i - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb

def _fast_acoustic_cues(x, sr, t_grid, return_raw_onset=False):
    """SciPy/NumPy equivalent of boundary._extract_acoustic_cues (avoids numba JIT stall)."""
    N = len(t_grid)
    if x is None or len(x) == 0 or N == 0:
        z = np.zeros(N, dtype=np.float32)
        return (z, z.copy(), np.zeros(N, dtype=np.float64)) if return_raw_onset else (z, z.copy())
    x_arr = np.asarray(x, dtype=np.float32)
    hop = B.canonical_hop_samples(sr)
    _, times_stft, Z = sig.stft(x_arr, fs=sr, window="hann", nperseg=1024, noverlap=1024 - hop, boundary="zeros", padded=True)
    stft_mag = np.abs(Z) * (1024.0 / 2.0)
    spectrum = stft_mag ** 2
    fb = _mel_filterbank_np(sr=sr, n_fft=1024, n_mels=64)
    mel = fb @ spectrum
    logmel = 10.0 * np.log10(np.maximum(mel, 1e-10))
    logmel = np.maximum(logmel, logmel.max() - 80.0).T
    rms = np.sqrt(np.mean(spectrum, axis=0) + 1e-12)
    logenergy_full = (20.0 * np.log10(np.maximum(rms, 1e-8))).astype(np.float32)
    flux = np.r_[0.0, np.maximum(np.diff(logmel, axis=0), 0.0).mean(axis=1)]
    onset_raw_full = flux / max(float(flux.max()), 1e-8)
    onset_full = onset_raw_full.astype(np.float32)
    logenergy_grid = np.interp(t_grid, times_stft, logenergy_full).astype(np.float32)
    onset = np.interp(t_grid, times_stft, onset_full).astype(np.float32)
    std = float(logenergy_grid.std())
    energy = ((logenergy_grid - float(logenergy_grid.mean())) / (std + 1e-6)).astype(np.float32)
    if return_raw_onset:
        return energy, onset, np.interp(t_grid, times_stft, onset_raw_full)
    return energy, onset

B._extract_acoustic_cues = _fast_acoustic_cues

AUDIO_PATH = WS / "datasets" / "vocadito" / "Audio" / "vocadito_1.wav"
ANN_PATH = WS / "datasets" / "vocadito" / "Annotations" / "Notes" / "vocadito_1_notesA1.csv"

# Load first 10 seconds of vocadito_1.wav and resample 44.1 kHz -> 22.05 kHz cleanly
x_raw, sr_in = sf.read(AUDIO_PATH, dtype="float32", always_2d=True)
x_mono = x_raw.mean(axis=1)
max_samples_in = int(10.0 * sr_in)
x_10s_in = x_mono[:max_samples_in]
x_10s = sig.resample_poly(x_10s_in, 1, 2).astype(np.float32) if sr_in == 44100 else x_10s_in.astype(np.float32)
sr = E.SR

# 1. PESTO pitch track
trk_v1 = E.pesto_track(x_10s, sr=sr)

# 2. Live FastTNet (studio_v1) boundary inference
m_v1 = B.load_boundary_model(B.V1_CHECKPOINT)
hints_v1 = B.extract_boundary_hints(trk_v1, x=x_10s, sr=sr, model=m_v1)
notes_v1 = B.notes_from_track_with_boundary_hints(trk_v1, boundary_hints=hints_v1, end_s=10.0)

# 3. Extract 20ms acoustic features for plotting (pitch, ok, conf, energy, flux)
aligned_v1 = B.align_track_to_20ms(trk_v1, sr=sr)
feats_v1 = B.extract_boundary_features(aligned_v1, x=x_10s, sr=sr, nin=5)

# 4. Live BPDRRepairTransformer multi-view inference
bpdr_live = RT.predict_multiview_bpdr(trk_v1, x=x_10s, sr=sr, boundary_hints=hints_v1)

# 5. Load human reference notes (A1) within [0, 10s]
human_notes = []
with ANN_PATH.open("r", encoding="utf-8") as f:
    for row in csv.reader(f):
        if len(row) >= 3:
            st, hz, dur = float(row[0]), float(row[1]), float(row[2])
            if st < 10.0:
                human_notes.append({"start": st, "end": min(10.0, st + dur), "hz": hz})

print(f"Live inference on vocadito_1.wav (0-10 s): {len(hints_v1['peaks_s'])} FastTNet boundary peaks, "
      f"{len(notes_v1)} predicted notes, {len(human_notes)} human A1 notes, "
      f"{len(bpdr_live['spans'])} BPDR multi-view spans.")
''')


CELL_FIG01 = dedent('''\
# Figure 1: Units & Concepts Primer (4-panel visual primer)
fig = plt.figure(figsize=(14.5, 9.2))
gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.22)
fig.suptitle("Figure 1: Musical & Machine-Learning Units Primer — Why Blind Pitch Repair Is Hard",
             fontsize=14.5, fontweight="bold", color=PAL["ink"], y=0.98)

# Panel A: Piano keys & 100-cent zoom ruler
ax = fig.add_subplot(gs[0, 0])
ax.set_title("A. What Is a 'Cent'? (1 Semitone = 100 Cents)", loc="left", pad=8)
# Draw 3 piano keys (C4, C#4, D4) at top
key_w = 0.28
for idx, (lbl, x0) in enumerate([("C4\\n(0 c)", 0.08), ("D4\\n(+200 c)", 0.38), ("E4\\n(+400 c)", 0.68)]):
    ax.add_patch(FancyBboxPatch((x0, 0.58), key_w, 0.34, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor="#ffffff", edgecolor=PAL["ink"], lw=1.2))
    ax.text(x0 + key_w/2, 0.67, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", color=PAL["ink"])
for x0, lbl in [(0.29, "C#4"), (0.59, "D#4")]:
    ax.add_patch(FancyBboxPatch((x0, 0.72), 0.14, 0.20, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor=PAL["ink"], edgecolor=PAL["ink"], lw=1.0))
    ax.text(x0 + 0.07, 0.82, lbl, ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")

# Zoom ruler from -50 c to +50 c around target note
ax.axhline(0.28, xmin=0.06, xmax=0.94, color=PAL["ink"], lw=2.0)
for c_val, xpos in [(-50, 0.08), (-25, 0.29), (0, 0.50), (25, 0.71), (50, 0.92)]:
    ax.plot([xpos, xpos], [0.25, 0.31], color=PAL["ink"], lw=1.6)
    ax.text(xpos, 0.19, f"{c_val:+d} c", ha="center", va="top", fontsize=8.5, fontweight="bold", color=PAL["ink"])

# Highlight natural expression +-19-25 c vs 25 c error overlap
ax.add_patch(patches.Rectangle((0.29, 0.32), 0.42, 0.10, facecolor=PAL["teal_soft"], edgecolor=PAL["teal"], lw=1.2))
ax.text(0.50, 0.37, "Natural Human Singing: +-19 to 25 c", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PAL["teal"])
ax.plot(0.71, 0.28, marker="o", markersize=9, color=PAL["red"], zorder=5)
ax.annotate("25 c mistake = looks identical\\nwithout a score reference!", xy=(0.71, 0.28), xytext=(0.56, 0.04),
            fontsize=8.2, fontweight="bold", color=PAL["red"],
            arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.3))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# Panel B: Clipping & Window Smearing (4096 vs 2048)
ax = fig.add_subplot(gs[0, 1])
ax.set_title("B. Waveform Clipping (>=0.999) & Window Smearing", loc="left", pad=8)
t_ms = np.linspace(0, 320, 640)
sig_clean = 0.65 * np.sin(2 * np.pi * t_ms / 18.0) * np.exp(-0.5 * ((t_ms - 160)/85)**2)
sig_clip = np.clip(sig_clean * 2.1, -0.999, 0.999)
ax.plot(t_ms, sig_clip, color=PAL["blue"], lw=1.1, label="Clipped mic signal (flat-tops >= 0.999)")
ax.axhline(0.999, color=PAL["red"], ls="--", lw=1.1)
ax.axhline(-0.999, color=PAL["red"], ls="--", lw=1.1)
ax.text(10, 1.05, "Clipping ceiling (+/-0.999) flattens peaks", fontsize=8.2, color=PAL["red"], fontweight="bold")

# 4096 vs 2048 window boxes
ax.add_patch(patches.Rectangle((67, -1.35), 186, 0.32, facecolor=PAL["red_soft"], edgecolor=PAL["red"], lw=1.2))
ax.text(160, -1.19, "pYIN 4096 samples = 186 ms (smears 50 ms onset!)", ha="center", va="center", fontsize=8.0, color=PAL["red"], fontweight="bold")
ax.add_patch(patches.Rectangle((113.5, -0.95), 93, 0.28, facecolor=PAL["green_soft"], edgecolor=PAL["green"], lw=1.2))
ax.text(160, -0.81, "2048 = 93 ms (2x sharper)", ha="center", va="center", fontsize=8.0, color=PAL["green"], fontweight="bold")
ax.set_xlim(0, 320); ax.set_ylim(-1.45, 1.25)
ax.set_xlabel("Time (milliseconds)"); ax.set_ylabel("Amplitude")

# Panel C: False Split, False Merge, Timing Jitter
ax = fig.add_subplot(gs[1, 0])
ax.set_title("C. Three Boundary Errors on a Sung Phrase", loc="left", pad=8)
rows_c = [
    ("True Notes", [(0.05, 0.42, "Note 1 (C4)"), (0.50, 0.44, "Note 2 (D4)")], PAL["teal_soft"], PAL["teal"]),
    ("False Split", [(0.05, 0.19, "1a"), (0.26, 0.21, "1b"), (0.50, 0.44, "Note 2")], PAL["amber_soft"], PAL["amber"]),
    ("False Merge", [(0.05, 0.89, "Merged C4+D4 (wrong average pitch!)")], PAL["red_soft"], PAL["red"]),
    ("Timing Jitter", [(0.14, 0.33, "Late"), (0.58, 0.36, "Late")], PAL["purple_soft"], PAL["purple"]),
]
for r_idx, (r_lbl, blocks, fc, ec) in enumerate(rows_c):
    y0 = 0.76 - r_idx * 0.23
    ax.text(0.01, y0 + 0.07, r_lbl, fontsize=8.8, fontweight="bold", color=PAL["ink"], va="center")
    for bx, bw, btxt in blocks:
        x_start = 0.23 + bx * 0.74
        w_box = bw * 0.74
        ax.add_patch(FancyBboxPatch((x_start, y0), w_box, 0.14, boxstyle="round,pad=0.008,rounding_size=0.015",
                                    facecolor=fc, edgecolor=ec, lw=1.2))
        ax.text(x_start + w_box/2, y0 + 0.07, btxt, ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["ink"])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# Panel D: Note F1 vs Onset F1, AUROC, 95% CI bars
ax = fig.add_subplot(gs[1, 1])
ax.set_title("D. How We Score Progress (F1, AUROC & 95% CI)", loc="left", pad=8)
add_box(ax, 0.03, 0.62, 0.44, 0.30, "Onset F1 vs Note F1",
        "Onset F1: Right start time (+-50 ms)\\nNote F1: Right start + pitch (+-50 c)",
        fc=PAL["sky"], ec=PAL["blue"], title_size=9, body_size=8)
add_box(ax, 0.53, 0.62, 0.44, 0.30, "AUROC (Detection Skill)",
        "0.50 = Random coin flip\\n0.63 = Blind model (weak)\\n0.85 = Target bar to pass",
        fc=PAL["amber_soft"], ec=PAL["amber"], title_size=9, body_size=8)
# Mini CI bar visual at bottom
ax.plot([0.20, 0.80], [0.28, 0.28], color=PAL["border"], lw=1.5)
ax.errorbar([0.48], [0.35], xerr=[[0.11], [0.11]], fmt="o", color=PAL["teal"], ecolor=PAL["teal"],
            elinewidth=2.5, capsize=6, markersize=8)
ax.text(0.48, 0.44, "Mean Estimate [95% Bootstrap CI]", ha="center", fontsize=8.8, fontweight="bold", color=PAL["teal"])
ax.text(0.48, 0.13, "If a difference's 95% CI crosses 0, we CANNOT claim a real win.",
        ha="center", fontsize=8.3, color=PAL["muted"], style="italic")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

save_fig(fig, "story_fig01_units_and_concepts_primer.png")
''')


CELL_FIG02 = dedent('''\
# Figure 2: Project Pipeline & Chronological 7-Act Story Map
fig = plt.figure(figsize=(14.5, 8.2))
gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.35], hspace=0.28)
fig.suptitle("Figure 2: J26-DS-339 Team Pipeline & Component 1's 7-Act Research Journey",
             fontsize=14.5, fontweight="bold", color=PAL["ink"], y=0.98)

# Top: 4-member pipeline
ax1 = fig.add_subplot(gs[0])
ax1.set_title("Top: 4-Member J26-DS-339 Harmonization Pipeline & Ownership Boundary", loc="left", pad=6)
members = [
    (0.02, "1. Praveen (Component 1)", "Vocal Input Validation,\\nFastTNet Boundaries &\\nActive Intent Confirmation", PAL["sky"], PAL["blue"], True),
    (0.27, "2. Vishwa (Component 2)", "Shared Melody Extraction\\n& Symbolic Note\\nRepresentation", PAL["card"], PAL["border"], False),
    (0.52, "3. Pasan (Component 3)", "Genre-Aware Chord\\nProgression & Harmonic\\nPlanning", PAL["card"], PAL["border"], False),
    (0.77, "4. Rahul (Component 4)", "Arrangement, Voicing\\n& Final Audio\\nSynthesis", PAL["card"], PAL["border"], False),
]
for mx, mtitle, mbody, mfc, mec, ours in members:
    add_box(ax1, mx, 0.18, 0.21, 0.66, mtitle, mbody, fc=mfc, ec=mec,
            lw=2.2 if ours else 1.2, title_size=9.5, body_size=8.3)
    if ours:
        ax1.text(mx + 0.105, 0.08, "THIS REPOSITORY (accepted.wav + sidecar.json)",
                 ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["blue"])
for x_arr in (0.235, 0.485, 0.735):
    add_arrow(ax1, x_arr, 0.51, x_arr + 0.03, 0.51, color=PAL["navy"], lw=2.0)
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")

# Bottom: 7-Act Story Roadmap
ax2 = fig.add_subplot(gs[1])
ax2.set_title("Bottom: Chronological 7-Act Story Roadmap (Oct 2026 -> Nov 24, 2026)", loc="left", pad=6)
acts = [
    ("Act I (Oct-Nov 6)", "Blind Repair Brick Wall\\nv1-v79: 4 families tie ~10%\\nAUROC 0.63 (Neg. Result)", PAL["red_soft"], PAL["red"]),
    ("Act II (Nov 7-17)", "Candidate R2 Control\\n12/12 healthy fits, but\\nall 3 arms FAIL safety gate", PAL["red_soft"], PAL["red"]),
    ("Act III (Nov 10-13)", "Studio Gatekeeper &\\nConfound Discovery\\n0/96 rejected; 4096->2048", PAL["amber_soft"], PAL["amber"]),
    ("Act IV (Nov 13-20)", "FastTNet Breakthrough\\n20 ms boundaries: 0.631 F1\\n+ Humming/Singing twist", PAL["green_soft"], PAL["green"]),
    ("Act V (Nov 21-24)", "4-View BPDR & Evaluator\\nSolves merge (39.9->9.3 c)\\nwhen reference exists", PAL["teal_soft"], PAL["teal"]),
    ("Act VI (Nov 22-24)", "AIC v0.2 & Span Repair\\nHarm 92.8% -> 19.6%/0.0%\\nCalibrated ECE + Rollback", PAL["green_soft"], PAL["green"]),
    ("Act VII (Nov 24)", "8-Screen Web App\\nPort 8505, PCM, 1/2/S\\n& Handoff Contract v0.2", PAL["sky"], PAL["blue"]),
]
ax2.plot([0.05, 0.95], [0.52, 0.52], color=PAL["navy"], lw=2.5, zorder=1)
for i, (atitle, abody, afc, aec) in enumerate(acts):
    x_c = 0.07 + i * 0.143
    y_box = 0.62 if i % 2 == 0 else 0.08
    ax2.scatter([x_c], [0.52], s=95, color=aec, edgecolor="white", linewidth=1.8, zorder=5)
    ax2.plot([x_c, x_c], [0.52, y_box + (0.0 if i % 2 == 0 else 0.30)], color=aec, lw=1.3, zorder=2)
    add_box(ax2, x_c - 0.068, y_box, 0.136, 0.30, atitle, abody, fc=afc, ec=aec,
            title_size=8.3, body_size=7.4, lw=1.4, radius=0.015)
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")

save_fig(fig, "story_fig02_project_pipeline_and_journey_map.png")
''')


CELL_FIG03 = dedent('''\
# Figure 3: Act I — The Blind-Repair Brick Wall (Honest Negative Result)
fig = plt.figure(figsize=(14.5, 5.4))
gs = GridSpec(1, 3, figure=fig, wspace=0.28)
fig.suptitle("Figure 3 (Act I): Why Reference-Free Blind Pitch Repair Hit a ~10% Brick Wall",
             fontsize=14, fontweight="bold", color=PAL["ink"], y=1.02)

# Panel A: 4 ML model families tied ~10% (of 200)
ax = fig.add_subplot(gs[0, 0])
fams = ["Transformer", "ExtraTrees", "TCN", "GRU"]
fixed = [23, 20, 19, 18]
bars = ax.bar(fams, fixed, color=[PAL["blue"], PAL["teal"], PAL["amber"], PAL["purple"]], width=0.58, edgecolor=PAL["ink"], lw=0.8)
ax.axhline(20, color=PAL["red"], ls="--", lw=1.3, label="~10% ceiling (20 / 200)")
ax.set_ylim(0, 60)
ax.set_ylabel("Verified Repairs (out of 200)")
ax.set_title("A. 4 Model Families Tie at ~10%", loc="left")
for b, v in zip(bars, fixed):
    ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v}/200\\n({v/2:.1f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
ax.legend(loc="upper right", fontsize=8)
ax.tick_params(axis="x", rotation=15)

# Panel B: Blind Detection AUROC vs Coin Flip vs Target
ax = fig.add_subplot(gs[0, 1])
cats = ["Random Coin\\nFlip", "Blind Model\\n(Observed)", "Declared\\nTarget Bar"]
aurocs = [0.50, 0.63, 0.85]
cols_b = [PAL["gray"], PAL["amber"], PAL["green"]]
bars_b = ax.bar(cats, aurocs, color=cols_b, width=0.52, edgecolor=PAL["ink"], lw=0.8)
ax.axhline(0.85, color=PAL["green"], ls="--", lw=1.2)
ax.set_ylim(0, 1.02)
ax.set_ylabel("Detection AUROC")
ax.set_title("B. Blind Error Detection AUROC", loc="left")
for b, v in zip(bars_b, aurocs):
    ax.text(b.get_x() + b.get_width()/2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.text(1.0, 0.72, "Gap = 0.22\\n(Information-limited!)", ha="center", fontsize=8.2, color=PAL["red"], fontweight="bold")

# Panel C: Uncorrected vs Blind vs Snap vs Oracle
ax = fig.add_subplot(gs[0, 2])
methods_c = ["Uncorrected\\nInput", "Blind ML\\nRepair", "Nearest-Semitone\\nSnap", "Oracle Ref.\\nSupplied"]
maes = [24.9, 21.0, 18.0, 8.6]
cols_c = [PAL["gray"], PAL["amber"], PAL["red"], PAL["green"]]
bars_c = ax.bar(methods_c, maes, color=cols_c, width=0.52, edgecolor=PAL["ink"], lw=0.8)
ax.set_ylim(0, 31)
ax.set_ylabel("Pitch Error MAE (cents, lower is better)")
ax.set_title("C. Only Reference Beats the Wall", loc="left")
labels_c = ["24.9 c", "~21 c", "33% false edits\\non natural singing", "8.6 c\\n(294/445 fixed)"]
for b, v, lbl in zip(bars_c, maes, labels_c):
    ax.text(b.get_x() + b.get_width()/2, v + 0.8, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")

save_fig(fig, "story_fig03_act1_blind_repair_brick_wall.png")
''')


CELL_FIG04 = dedent('''\
# Figure 4: Act II — Candidate R2 Courtroom Verdict (from real R2 control JSON)
fig = plt.figure(figsize=(14.5, 5.5))
gs = GridSpec(1, 3, figure=fig, wspace=0.28)
fig.suptitle("Figure 4 (Act II): Candidate R2 Weight-Matched Control — Healthy Training, Failed Blind Repair",
             fontsize=14, fontweight="bold", color=PAL["ink"], y=1.02)

# Panel A: Fit-health rescue
ax = fig.add_subplot(gs[0, 0])
stages = ["Nov 7\\nInitial", "+2.0 Gate\\nOffset", "1.5855x Weight\\nMatched (R2)"]
healthy_pct = [3/12*100, 6/11*100, 12/12*100]
lbls_a = ["3 / 12\\n(25%)", "6 / 11\\n(55%)", "12 / 12\\n(100%)"]
bars_a = ax.bar(stages, healthy_pct, color=[PAL["red"], PAL["amber"], PAL["green"]], width=0.52, edgecolor=PAL["ink"], lw=0.8)
ax.set_ylim(0, 122)
ax.set_ylabel("Healthy Fits (%)")
ax.set_title("A. Fit-Health Rescue (0.92 Grad Cosine)", loc="left")
for b, pct, lbl in zip(bars_a, healthy_pct, lbls_a):
    ax.text(b.get_x() + b.get_width()/2, pct + 3, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
ax.text(1.0, 92, "Discovered 0.92 cosine\\nbetween loss gradients", ha="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc=PAL["sky"], ec=PAL["blue"]))

# Panel B: 3-arm corrupted response error (read from r2_ctrl)
ax = fig.add_subplot(gs[0, 1])
def arm_corrupt_mae(arm_key):
    vals = []
    for cond in ("split", "merge", "jitter"):
        for g in r2_ctrl["arms"][arm_key][cond]["raw"]["groups"]:
            if g["positive_mae_cents"] is not None:
                vals.append(g["positive_mae_cents"])
    return float(np.mean(vals))

mae_frame = arm_corrupt_mae("frame_only")
mae_bpdr = arm_corrupt_mae("bpdr")
mae_aug = arm_corrupt_mae("augmentation_only")
arms_b = ["Raw\\nBaseline", "frame_only\\n(1.5855x)", "bpdr\\n(1.0x+resp)", "aug_only\\n(1.5855x)"]
vals_b = [24.91, mae_frame, mae_bpdr, mae_aug]
bars_b = ax.bar(arms_b, vals_b, color=[PAL["gray"], PAL["blue"], PAL["teal"], PAL["amber"]], width=0.54, edgecolor=PAL["ink"], lw=0.8)
ax.set_ylim(0, 30)
ax.set_ylabel("Corrupted Positive MAE (cents)")
ax.set_title("B. 3-Arm Corrupted Error (All FAIL)", loc="left")
for b, v in zip(bars_b, vals_b):
    tag = "" if v > 24 else "\\n(FAIL)"
    ax.text(b.get_x() + b.get_width()/2, v + 0.6, f"{v:.2f} c{tag}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

# Panel C: Per-singer false correction on untouched originals (S29 breaches 3.0 c)
ax = fig.add_subplot(gs[0, 2])
groups_raw = r2_ctrl["arms"]["bpdr"]["split"]["raw"]["groups"]
s_names = [g["group"].replace("HumTrans:", "HT:") for g in groups_raw if g["original_mae_cents"] is not None]
s_vals_bpdr = [g["original_mae_cents"] for g in groups_raw if g["original_mae_cents"] is not None]
order = np.argsort(s_vals_bpdr)
s_names_ord = [s_names[i] for i in order]
s_vals_ord = [s_vals_bpdr[i] for i in order]
bar_cols = [PAL["red"] if v > 3.0 else PAL["teal"] for v in s_vals_ord]
ax.barh(s_names_ord, s_vals_ord, color=bar_cols, edgecolor=PAL["ink"], lw=0.6)
ax.axvline(3.0, color=PAL["red"], ls="--", lw=1.6, label="3.0 c Safety Ceiling")
ax.set_xlim(0, 5.8)
ax.set_xlabel("False Correction on Untouched Originals (cents)")
ax.set_title("C. Per-Singer False Edits (S29 Breaches)", loc="left")
ax.text(4.35, len(s_names_ord) - 2.6, "S29: 4.73–5.04 c\\n(Breaches 3.0 c!)", color=PAL["red"], fontsize=8.0, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc=PAL["red_soft"], ec=PAL["red"]))
ax.legend(loc="lower right", fontsize=8)
ax.tick_params(axis="y", labelsize=7.5)

save_fig(fig, "story_fig04_act2_r2_courtroom_verdict.png")
''')


CELL_FIG05 = dedent('''\
# Figure 5: Act III — Studio Gatekeeper & Exposing Two Confounds
fig = plt.figure(figsize=(14.5, 5.6))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.35], wspace=0.22)
fig.suptitle("Figure 5 (Act III): Do-No-Harm Gatekeeper & Exposing Two Major Confound Illusions",
             fontsize=14, fontweight="bold", color=PAL["ink"], y=1.02)

# Panel A: Do-No-Harm Gatekeeper summary
ax = fig.add_subplot(gs[0, 0])
ax.set_title("A. Do-No-Harm Gatekeeper & clean.choose", loc="left", pad=8)
acc_n = validation_ev["status_counts"].get("ACCEPT_UNCHANGED", 95) + validation_ev["status_counts"].get("ACCEPT_PREPARED", 1)
rej_n = len(validation_ev.get("rejections", []))
add_box(ax, 0.04, 0.68, 0.92, 0.26,
        f"Validation Audit: {rej_n} / {acc_n} False Rejections",
        f"95 ACCEPT_UNCHANGED + 1 ACCEPT_PREPARED\\nLocated Clipping (>=0.999), Silence & Speech checks",
        fc=PAL["green_soft"], ec=PAL["green"], title_size=10, body_size=8.4)
add_box(ax, 0.04, 0.35, 0.92, 0.27,
        "clean.choose Do-No-Harm Selector",
        "Accepts spectral-gate cleanup ONLY if:\\n1) PESTO confidence gain >= +0.01\\n2) Median pitch shift <= 25 c & voicing loss <= 5%",
        fc=PAL["sky"], ec=PAL["blue"], title_size=9.5, body_size=8.2)
add_box(ax, 0.04, 0.04, 0.92, 0.25,
        "R1 Note-Centre Estimator (498 Clips)",
        f"0.2 s Rolling Median: {r1_acc['summary']['roll10']:.1f} c MAE\\nBeats learned estimators (~25.1 c), but NO-GO on shift",
        fc=PAL["amber_soft"], ec=PAL["amber"], title_size=9.5, body_size=8.2)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# Panel B: Confounds (Volume Norm + Frame Length 4096->2048)
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title("B. Exposing Volume-Norm & Frame-Length Confounds (21 Clean Clips)", loc="left", pad=8)
p_unnorm = pesto_vs_pyin["summary"]["clean"]["mean_f1"]["pesto_unnormalized"]
p_norm = pesto_vs_pyin["summary"]["clean"]["mean_f1"]["pesto_original"]
py_4096 = frame_ctrl["summary"]["clean"]["mean"]["pyin_4096_C1_today"]["onset_pitch_f1_50ms"]
py_2048 = frame_ctrl["summary"]["clean"]["mean"]["pyin_2048_C2"]["onset_pitch_f1_50ms"]
py_1024 = frame_ctrl["summary"]["clean"]["mean"]["pyin_1024_C2"]["onset_pitch_f1_50ms"]

labels_b = ["pYIN 4096\\n(186 ms)", "PESTO\\nUnnormalized", "pYIN 1024\\n(46 ms)", "pYIN 2048\\n(93 ms)", "PESTO\\nNormalized"]
vals_b = [py_4096, p_unnorm, py_1024, py_2048, p_norm]
cols_b = [PAL["red"], PAL["amber"], PAL["teal"], PAL["blue"], PAL["green"]]
bars_b = ax2.bar(labels_b, vals_b, color=cols_b, width=0.56, edgecolor=PAL["ink"], lw=0.8)
ax2.set_ylim(0, 0.62)
ax2.set_ylabel("Note F1 (50 ms onset + 50 c pitch)")
for b, v in zip(bars_b, vals_b):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

ax2.annotate("88% of raw gap was\\nframe length (4096->2048)!", xy=(3, py_2048), xytext=(1.55, 0.545),
             fontsize=8.5, fontweight="bold", color=PAL["navy"],
             bbox=dict(boxstyle="round,pad=0.3", fc=PAL["sky"], ec=PAL["blue"]),
             arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.4))
ax2.text(2.0, 0.595, "Note: PESTO still wins by +0.086 F1 at 0 dB heavy noise (robustness advantage).",
         ha="center", fontsize=8.0, color=PAL["muted"], style="italic")

save_fig(fig, "story_fig05_act3_studio_gatekeeper_and_confounds.png")
''')


CELL_FIG06 = dedent('''\
# Figure 6: FastTNet Architecture Blueprint (47,234 params)
fig, ax = plt.subplots(figsize=(14.5, 6.8))
ax.set_title("Figure 6: FastTNet (studio_v1, 47,234 Parameters) — 20 ms Note-Boundary Detector Blueprint",
             fontsize=13.5, fontweight="bold", color=PAL["ink"], pad=12)

# Input block
add_box(ax, 0.02, 0.54, 0.17, 0.36, "5 Canonical Inputs\\n(20 ms / 50 Hz grid)",
        "1. Pitch (cents/100)\\n2. Voiced flag (ok)\\n3. PESTO confidence\\n4. STFT log-energy\\n5. 64-mel onset flux",
        fc=PAL["sky"], ec=PAL["blue"], title_size=9.2, body_size=8.0)

# Deltas block
add_box(ax, 0.02, 0.12, 0.17, 0.34, "+ 5 Multi-Scale Deltas\\n(Computed Inside)",
        "dp1, dok (1-frame)\\n+ Left-vs-Right pitch\\nsteps at w = 3, 6, 10\\n(60, 120, 200 ms)",
        fc=PAL["teal_soft"], ec=PAL["teal"], title_size=9.2, body_size=8.0)

# Concat + Conv1d
add_box(ax, 0.23, 0.33, 0.14, 0.34, "In-Proj Conv1d\\n(10 -> 32 ch, k=3)",
        "Combines 5 raw +\\n5 delta channels\\ninto 32 features",
        fc=PAL["card"], ec=PAL["navy"], title_size=9.2, body_size=8.0)

# Dilated stack
add_box(ax, 0.41, 0.54, 0.22, 0.36, "4 Dilated Conv1d Blocks\\n(d = 1, 2, 4, 8; k=5)",
        "Fine 20 ms resolution\\nResidual GELU stack\\nSees local attacks &\\nvibrato cycles",
        fc=PAL["purple_soft"], ec=PAL["purple"], title_size=9.2, body_size=8.0)

# Stride-4 Attention branch
add_box(ax, 0.41, 0.10, 0.22, 0.36, "Stride-4 Attention (16x faster)\\n2 Layers, 4 Heads, d=32",
        "Downsample 4x (80 ms)\\n+ PosConv (k=7, groups=32)\\nCaptures phrase-level\\ncontext, then ConvTranspose",
        fc=PAL["amber_soft"], ec=PAL["amber"], title_size=9.0, body_size=7.9)

# Skip Highway Gate
add_box(ax, 0.67, 0.33, 0.13, 0.34, "20 ms Skip Highway\\n+ gate = 0.2",
        "z = z_fine +\\n0.2 * GELU(z_attn)\\nPreserves sharp\\n20 ms timing!",
        fc=PAL["green_soft"], ec=PAL["green"], title_size=9.2, body_size=8.0)

# Output + Post-processing
add_box(ax, 0.84, 0.22, 0.14, 0.56, "Peak Picker\\n& Calibration",
        "Conv1d(32->1, k=1)\\n+ eval_logit_bias = 0.9\\nSigmoid -> Prob(t)\\n\\nThreshold thr = 0.80\\nMin spacing >= 100 ms\\n(5 frames)",
        fc=PAL["red_soft"], ec=PAL["red"], title_size=9.2, body_size=8.0)

add_arrow(ax, 0.19, 0.72, 0.23, 0.54)
add_arrow(ax, 0.19, 0.29, 0.23, 0.46)
add_arrow(ax, 0.37, 0.50, 0.41, 0.70)
add_arrow(ax, 0.52, 0.54, 0.52, 0.46)
add_arrow(ax, 0.63, 0.72, 0.67, 0.54)
add_arrow(ax, 0.63, 0.28, 0.67, 0.46)
add_arrow(ax, 0.80, 0.50, 0.84, 0.50)

ax.text(0.50, 0.02, "Why it works: Fine 20 ms dilated convolutions keep onset timing sharp, while stride-4 attention sees full-phrase context at 1/16th the compute cost.",
        ha="center", fontsize=9.0, fontweight="bold", color=PAL["navy"])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

save_fig(fig, "story_fig06_fasttnet_architecture_blueprint.png")
''')


CELL_FIG07 = dedent('''\
# Figure 7: Vocadito Step-by-Step Climb & Corruption Robustness
fig = plt.figure(figsize=(14.5, 5.6))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.24)
fig.suptitle("Figure 7: Real-Audio Vocadito Climb (+0.145 Note F1 over PESTO) & Timing-Jitter Stability",
             fontsize=14, fontweight="bold", color=PAL["ink"], y=1.02)

# Panel A: Step-by-step climb from real benchmark JSONs
ax = fig.add_subplot(gs[0, 0])
pyin_nf1 = voc_clean["summary"]["pyin_4096"]["note_f1"][0]
pesto_nf1 = voc_clean["summary"]["pesto_notes_from_track"]["note_f1"][0]
ext_nf1 = aic_eval["vocadito"]["ablation"]["methods"]["segment_median_extractor_boundaries"]["note_f1"][0]
pre_nf1 = voc_clean["summary"]["studio_v1_pre_parity_100hz_thr05"]["note_f1"][0]
v1_nf1 = voc_clean["summary"]["studio_v1"]["note_f1"][0]
v1_of1 = voc_clean["summary"]["studio_v1"]["onset_f1"][0]

steps_lbl = ["pYIN 4096\\nBaseline", "PESTO\\nNote Track", "Pre-Parity\\n(100Hz, 0.5)", "Seg-Median +\\nExtractor Edges", "FastTNet\\nstudio_v1"]
vals_a = [pyin_nf1, pesto_nf1, pre_nf1, ext_nf1, v1_nf1]
cols_a = [PAL["gray"], PAL["amber"], PAL["purple"], PAL["teal"], PAL["blue"]]
bars_a = ax.bar(steps_lbl, vals_a, color=cols_a, width=0.56, edgecolor=PAL["ink"], lw=0.8)
ax.set_ylim(0, 0.85)
ax.set_ylabel("Vocadito Note F1 (39 windows, 14 singers)")
ax.set_title("A. Decomposing the Climb (Honest Attribution)", loc="left")
for b, v in zip(bars_a, vals_a):
    ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

ax.annotate("+0.115 (~80% of gain)\\nfrom Segment-Median rule!", xy=(3, ext_nf1), xytext=(1.55, 0.72),
            fontsize=8.3, fontweight="bold", color=PAL["teal"],
            bbox=dict(boxstyle="round,pad=0.3", fc=PAL["teal_soft"], ec=PAL["teal"]),
            arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=1.3))
ax.text(4, v1_nf1 + 0.075, f"Onset F1: {v1_of1:.3f}", ha="center", fontsize=8.2, fontweight="bold", color=PAL["navy"])

# Panel B: Clean / Split / Merge / Jitter stability from e2e_fit_results.json
ax2 = fig.add_subplot(gs[0, 1])
from collections import defaultdict
rows_v1 = [r for r in e2e_fit["rows"] if r["split"] == "vocadito" and r["arch"] == "transformer" and r["arm"] == "frame_only" and r["seed"] == 339]
by_singer = defaultdict(list)
for r in rows_v1:
    by_singer[r["person"]].append(r)

conds = ["clean", "split", "merge", "jitter"]
mod_means = [float(np.mean([np.mean([x[f"note_model_{c}"] for x in v]) for v in by_singer.values()])) for c in conds]
ext_means = [float(np.mean([np.mean([x[f"note_ext_{c}"] for x in v]) for v in by_singer.values()])) for c in conds]

x_idx = np.arange(len(conds))
w = 0.35
b1 = ax2.bar(x_idx - w/2, ext_means, width=w, label="Extractor Edges", color=PAL["amber"], edgecolor=PAL["ink"], lw=0.8)
b2 = ax2.bar(x_idx + w/2, mod_means, width=w, label="FastTNet (studio_v1)", color=PAL["blue"], edgecolor=PAL["ink"], lw=0.8)
ax2.set_xticks(x_idx); ax2.set_xticklabels(["Clean", "False Split", "False Merge", "Timing Jitter"])
ax2.set_ylim(0.35, 0.68)
ax2.set_ylabel("Singer-Macro Note F1")
ax2.set_title("B. Robustness Under Boundary Corruptions", loc="left")
for b, v in zip(b1, ext_means):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
for b, v in zip(b2, mod_means):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax2.legend(loc="lower left", fontsize=8.3)
ax2.annotate("Extractor collapses\\n0.562 -> 0.479", xy=(3 - w/2, ext_means[-1]), xytext=(1.55, 0.415),
             fontsize=8.2, fontweight="bold", color=PAL["red"],
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["red"], alpha=0.95),
             arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.3))

save_fig(fig, "story_fig07_vocadito_step_by_step_climb.png")
''')


CELL_FIG08 = dedent('''\
# Figure 8: Humming-vs-Singing Domain Twist + Live vocadito_1.wav Signal Trace
fig = plt.figure(figsize=(14.5, 8.8))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.35], hspace=0.36, wspace=0.22)
fig.suptitle("Figure 8: The Humming-vs-Singing Domain Twist (v1–v5) & Live Inference on vocadito_1.wav",
             fontsize=14, fontweight="bold", color=PAL["ink"], y=0.98)

# Panel A1: FastTNet v1..v5 across Clean / 10dB / 0dB on Vocadito Singing
ax1 = fig.add_subplot(gs[0, 0])
models_k = ["studio_v1", "studio_v2", "studio_v2_bpdr", "studio_v4", "studio_v5"]
m_labels = ["v1\\n(default)", "v2", "v2_bpdr", "v4", "v5\\n(16-ch)"]
c_vals = [voc_clean["summary"][m]["note_f1"][0] for m in models_k]
n10_vals = [voc_noisy["levels"]["10db"]["summary"][m]["note_f1"][0] for m in models_k]
n0_vals = [voc_noisy["levels"]["0db"]["summary"][m]["note_f1"][0] for m in models_k]

x_m = np.arange(len(models_k))
w = 0.25
ax1.bar(x_m - w, c_vals, width=w, label="Clean Singing", color=PAL["blue"], edgecolor=PAL["ink"], lw=0.6)
ax1.bar(x_m, n10_vals, width=w, label="10 dB Noise", color=PAL["teal"], edgecolor=PAL["ink"], lw=0.6)
ax1.bar(x_m + w, n0_vals, width=w, label="0 dB Heavy Noise", color=PAL["amber"], edgecolor=PAL["ink"], lw=0.6)
ax1.set_xticks(x_m); ax1.set_xticklabels(m_labels)
ax1.set_ylim(0.45, 0.72)
ax1.set_ylabel("Vocadito Note F1")
ax1.set_title("A1. Vocadito Singing: v1 Beats v5 (0.631 vs 0.576)", loc="left")
ax1.legend(loc="lower left", fontsize=7.8, ncol=3)
ax1.text(0 - w, c_vals[0] + 0.014, f"{c_vals[0]:.3f}", ha="center", fontsize=7.2, fontweight="bold", color=PAL["blue"])
ax1.text(4 - w, c_vals[4] + 0.014, f"{c_vals[4]:.3f}", ha="center", fontsize=7.2, fontweight="bold", color=PAL["red"])

# Panel A2: HumTrans dev_M02 twist + v1 error diagnosis
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title("A2. Humming Twist (dev_M02) & v1 Error Diagnosis", loc="left")
# Left side bars: dev_M02 Onset F1
ax2.bar([0, 1], [0.754, 0.804], width=0.45, color=[PAL["gray"], PAL["green"]], edgecolor=PAL["ink"], lw=0.8)
ax2.text(0, 0.765, "0.754", ha="center", fontsize=8.5, fontweight="bold")
ax2.text(1, 0.815, "0.804 (+5.0 pts)", ha="center", fontsize=8.5, fontweight="bold", color=PAL["green"])
# Right side diagnosis callout
fp_clean = sum(v1_diag["vocadito"]["clean"]["false_positives"][k] for k in ("within_note_vibrato_like", "within_note_steady", "unvoiced_region"))
fp_0db = sum(v1_diag["vocadito"]["0dB"]["false_positives"][k] for k in ("within_note_vibrato_like", "within_note_steady", "unvoiced_region"))
rep_miss = v1_diag["vocadito"]["clean"]["false_negatives"]["same_pitch_repeat"]
rep_tot = v1_diag["vocadito"]["clean"]["ref_notes_same_pitch_as_previous"]
ax2.set_xticks([0, 1]); ax2.set_xticklabels(["v1 on HumTrans\\ndev_M02", "v5 on HumTrans\\ndev_M02"])
ax2.set_xlim(-0.6, 3.2); ax2.set_ylim(0.5, 0.95)
ax2.set_ylabel("HumTrans dev_M02 Onset F1")
add_box(ax2, 1.55, 0.54, 1.58, 0.36, "v1 Diagnosis (Real Data)",
        f"Repeated-note miss: {rep_miss}/{rep_tot} ({rep_miss/rep_tot*100:.1f}%)\\n"
        f"Interior FP: {fp_clean} (clean) -> {fp_0db} (0 dB)\\n"
        "Lesson: Humming != softer\\nsinging transitions",
        fc=PAL["amber_soft"], ec=PAL["amber"], title_size=8.6, body_size=7.4)

# Panel B: Live signal trace on vocadito_1.wav (0-10 s)
gs_b = gs[1, :].subgridspec(2, 1, height_ratios=[1.5, 0.85], hspace=0.14)
ax3 = fig.add_subplot(gs_b[0])
ax4 = fig.add_subplot(gs_b[1], sharex=ax3)

t_grid = aligned_v1["t"]
f0_hz = aligned_v1["f0"]
voiced = aligned_v1["voiced"] & np.isfinite(f0_hz) & (f0_hz > 0)
midi_vals = np.full_like(f0_hz, np.nan)
midi_vals[voiced] = 69.0 + 12.0 * np.log2(f0_hz[voiced] / 440.0)

ax3.set_title("B. Live FastTNet Inference on vocadito_1.wav (0–10 s): F0, Spectral Flux, Pitch Deltas, Probs (thr=0.80) & Notes", loc="left")
ax3.plot(t_grid, midi_vals, color=PAL["navy"], lw=1.6, label="PESTO Pitch Track (MIDI)")
for hn in human_notes:
    hm = 69.0 + 12.0 * np.log2(hn["hz"] / 440.0)
    ax3.plot([hn["start"], hn["end"]], [hm, hm], color=PAL["green"], lw=4.5, alpha=0.55)
ax3.plot([], [], color=PAL["green"], lw=4.5, alpha=0.6, label="Human Notes (A1)")
for pn in notes_v1:
    ax3.plot([pn["onset_s"], pn["onset_s"] + pn["duration_s"]], [pn["pitch_midi"], pn["pitch_midi"]], color=PAL["red"], lw=1.8, ls="--")
ax3.plot([], [], color=PAL["red"], lw=1.8, ls="--", label="FastTNet Notes")
ax3.set_xlim(0, 10.0); ax3.set_ylabel("Pitch (MIDI)")
ax3.legend(loc="upper left", fontsize=7.8, ncol=3)
plt.setp(ax3.get_xticklabels(), visible=False)

# Twin axis for FastTNet boundary probability
ax3_p = ax3.twinx()
t_probs = np.array(hints_v1["times_s"])
probs = np.array(hints_v1["probabilities"])
ax3_p.fill_between(t_probs, 0, probs, color=PAL["amber"], alpha=0.22)
ax3_p.plot(t_probs, probs, color=PAL["amber"], lw=1.0, alpha=0.85, label="FastTNet P(boundary)")
ax3_p.axhline(0.80, color=PAL["red"], ls=":", lw=1.2)
for pk_t in hints_v1["peaks_s"]:
    ax3_p.axvline(pk_t, color=PAL["red"], alpha=0.32, lw=0.9)
ax3_p.set_ylim(0, 1.35); ax3_p.set_ylabel("P(boundary)", color=PAL["amber"])
ax3_p.text(9.88, 0.84, "thr=0.80", color=PAL["red"], fontsize=7.8, fontweight="bold", ha="right")

# Sub-panel ax4: Spectral Flux & Pitch Deltas
flux_norm = feats_v1[:, 4]
dp_semitones = np.r_[0.0, np.abs(np.diff(np.nan_to_num(midi_vals, nan=0.0)))]
dp_semitones[~voiced] = 0.0
dp_norm = np.clip(dp_semitones / 2.0, 0.0, 1.0)
ax4.plot(t_grid, flux_norm, color=PAL["teal"], lw=1.2, label="Spectral Flux (norm)")
ax4.plot(t_grid, dp_norm, color=PAL["purple"], lw=1.1, alpha=0.85, label="Pitch Delta |dF0| (norm)")
for pk_t in hints_v1["peaks_s"]:
    ax4.axvline(pk_t, color=PAL["red"], alpha=0.32, lw=0.9)
ax4.set_xlim(0, 10.0); ax4.set_ylim(0, 1.15)
ax4.set_xlabel("Time (seconds)"); ax4.set_ylabel("Cue Strength")
ax4.legend(loc="upper right", fontsize=7.8, ncol=2)

save_fig(fig, "story_fig08_humming_vs_singing_domain_twist.png")
''')


CELL_FIG09 = dedent('''\
# Figure 9: BPDR 4-View Gate, Benchmark Bars & Dual-Mode Singing Evaluator
fig = plt.figure(figsize=(14.5, 5.8))
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.0], wspace=0.25)
fig.suptitle("Figure 9 (Act V): Reference-Conditioned BPDR (120,629 Params) & Dual-Mode Singing Evaluator",
             fontsize=13.8, fontweight="bold", color=PAL["ink"], y=1.02)

# Panel A: Dual-Pathway Disentanglement Gate Diagram
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_title("A. Dual-Pathway Gate & 3-View S_B(t)", loc="left", pad=8)
add_box(ax1, 0.04, 0.66, 0.42, 0.26, "Acoustic Pathway", "6 channels + 4 deltas\\nDilated + Stride-4 Attn", fc=PAL["sky"], ec=PAL["blue"], title_size=8.6, body_size=7.6)
add_box(ax1, 0.04, 0.34, 0.42, 0.26, "Span Pathway", "seg_dev, seg_center,\\nseg_internal_std, B(t)", fc=PAL["amber_soft"], ec=PAL["amber"], title_size=8.6, body_size=7.6)
add_box(ax1, 0.54, 0.48, 0.42, 0.30, "Gate g(t) in [0, 1]", "Closes (g->0) when\\nseg_internal_std spikes\\non a false merge!", fc=PAL["teal_soft"], ec=PAL["teal"], title_size=8.8, body_size=7.8)
add_box(ax1, 0.54, 0.08, 0.42, 0.30, "Runtime 3-View Check", "Run B_0, B_split, B_merge\\nIf S_B(t) > 6.0 c:\\nHold / Ask User!", fc=PAL["red_soft"], ec=PAL["red"], title_size=8.6, body_size=7.6)
add_arrow(ax1, 0.46, 0.78, 0.54, 0.66)
add_arrow(ax1, 0.46, 0.46, 0.54, 0.58)
add_arrow(ax1, 0.75, 0.48, 0.75, 0.38)
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")

# Panel B: 4-View Benchmark Bars
ax2 = fig.add_subplot(gs[0, 1])
s_aug = bpdr_bench["summary_by_arm"]["augmentation_only"]
s_bpdr = bpdr_bench["summary_by_arm"]["bpdr"]
metrics_b = ["False-Merge\\nMAE (c)", "Timing-Jitter\\nMAE (c)", "Boundary\\nSensitivity S_B"]
v_aug = [s_aug["mean_merge_mae"], s_aug["mean_jitter_mae"], s_aug["mean_boundary_sensitivity_lb"]]
v_bpdr = [s_bpdr["mean_merge_mae"], s_bpdr["mean_jitter_mae"], s_bpdr["mean_boundary_sensitivity_lb"]]
xb = np.arange(len(metrics_b))
wb = 0.35
b1 = ax2.bar(xb - wb/2, v_aug, width=wb, label="augmentation_only", color=PAL["red"], edgecolor=PAL["ink"], lw=0.7)
b2 = ax2.bar(xb + wb/2, v_bpdr, width=wb, label="bpdr (4-View)", color=PAL["teal"], edgecolor=PAL["ink"], lw=0.7)
ax2.set_xticks(xb); ax2.set_xticklabels(metrics_b)
ax2.set_ylim(0, 48)
ax2.set_ylabel("Error / Sensitivity (cents, lower is better)")
ax2.set_title("B. 4-View Benchmark (Ref-Supplied)", loc="left")
for b, v in zip(b1, v_aug):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
for b, v in zip(b2, v_bpdr):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax2.legend(loc="upper right", fontsize=8.0)

# Panel C: Dual-Mode Singing Evaluator
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_title("C. Dual-Mode Singing Evaluator", loc="left", pad=8)
t_vib = np.linspace(0, 1.0, 200)
c_vib = 22.0 * np.sin(2 * np.pi * 5.5 * t_vib)
c_drift = np.linspace(5, -42, 200)
ax3.plot(t_vib, c_vib, color=PAL["green"], lw=2.0, label="3.5–8.0 Hz Vibrato (Kept as In-Tune!)")
ax3.plot(t_vib, c_drift, color=PAL["red"], lw=2.0, ls="--", label="Flat / Sharp / Pitch Drift (Flagged)")
ax3.axhspan(-25, 25, color=PAL["green_soft"], alpha=0.35)
ax3.set_ylim(-55, 45); ax3.set_xlabel("Note Span Time (s)"); ax3.set_ylabel("Deviation (cents)")
ax3.legend(loc="lower left", fontsize=7.6)
ax3.text(0.50, 32, "Scorecard: 50% Pitch + 30% Timing + 20% Stability",
         ha="center", fontsize=8.0, fontweight="bold", color=PAL["navy"],
         bbox=dict(boxstyle="round,pad=0.25", fc=PAL["sky"], ec=PAL["blue"]))

save_fig(fig, "story_fig09_bpdr_4view_gate_and_evaluator.png")
''')


CELL_FIG10 = dedent('''\
# Figure 10: AIC v0.2 Harm Reduction (H-I3) & Budget Curves (K=0..5)
fig = plt.figure(figsize=(14.5, 5.6))
gs = GridSpec(1, 3, figure=fig, wspace=0.26)
fig.suptitle("Figure 10 (Act VI): Active Intent Confirmation (AIC v0.2) — Crushing Harm & Budget Curves",
             fontsize=14, fontweight="bold", color=PAL["ink"], y=1.02)

# Panel A: H-I3 Harm Rate on 53 untouched originals
ax1 = fig.add_subplot(gs[0, 0])
hi3 = aic_eval["v64_pitch"]["h_i3_do_no_harm"]
modes_h = ["Auto-Repair\\nEvery Candidate", "AIC (K=3)\\n10%-Flip Noisy", "AIC (K=3)\\nOracle Listener"]
vals_h = [hi3["auto_repair_every_candidate_pct"][0], hi3["aic_noisy_user_pct"][0], hi3["aic_oracle_user_pct"][0]]
lo_h = [vals_h[0] - hi3["auto_repair_every_candidate_pct"][1], vals_h[1] - hi3["aic_noisy_user_pct"][1], 0.0]
hi_h = [hi3["auto_repair_every_candidate_pct"][2] - vals_h[0], hi3["aic_noisy_user_pct"][2] - vals_h[1], 0.0]
bars_h = ax1.bar(modes_h, vals_h, yerr=[lo_h, hi_h], capsize=5,
                 color=[PAL["red"], PAL["amber"], PAL["green"]], width=0.52, edgecolor=PAL["ink"], lw=0.8)
ax1.set_ylim(0, 114)
ax1.set_ylabel("Untouched Originals Harmed (%)")
ax1.set_title("A. H-I3 Harm Rate (n = 53 Originals)", loc="left")
for b, v, hi_e in zip(bars_h, vals_h, hi_h):
    ax1.text(b.get_x() + b.get_width()/2, v + hi_e + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

# Panel B1: Vocadito Boundary Note F1 vs K=0..5
ax2 = fig.add_subplot(gs[0, 1])
k_grid = aic_eval["k_grid"]
curves_b = aic_eval["vocadito"]["curves"]["oracle_A1"]
styles = {
    "none": ("none (0 questions)", PAL["gray"], "--", "s"),
    "random": ("random", PAL["amber"], "-.", "^"),
    "lowest_confidence": ("lowest_confidence", PAL["teal"], "-", "o"),
    "eig": ("eig (ties lowest_conf)", PAL["blue"], "-", "D"),
}
for strat, (lbl, col, ls, mk) in styles.items():
    ys = [pt["note_f1"][0] for pt in curves_b[strat]]
    ax2.plot(k_grid, ys, label=lbl, color=col, ls=ls, marker=mk, lw=1.8, markersize=5)
ceil_b = aic_eval["vocadito"]["recall_ceiling"]["note_f1_all_candidates_answered_by_oracle"][0]
ax2.axhline(ceil_b, color=PAL["green"], ls=":", lw=1.4, label=f"Oracle Ceiling ({ceil_b:.3f})")
ax2.set_xticks(k_grid); ax2.set_xlabel("Question Budget K")
ax2.set_ylabel("Vocadito Note F1 (Oracle A1)")
ax2.set_title("B. Boundary Budget Curve (K = 0..5)", loc="left")
ax2.legend(loc="lower right", fontsize=7.6)

# Panel B2: v64 Pitch MAE vs K=0..5
ax3 = fig.add_subplot(gs[0, 2])
curves_p = aic_eval["v64_pitch"]["curves"]
for strat, (lbl, col, ls, mk) in styles.items():
    ys = [pt["pos_mae_cents"][0] for pt in curves_p[strat]]
    ax3.plot(k_grid, ys, label=lbl, color=col, ls=ls, marker=mk, lw=1.8, markersize=5)
ceil_p = aic_eval["v64_pitch"]["recall_ceiling"]["pos_mae_cents_if_every_candidate_answered_correctly"][0]
ax3.axhline(ceil_p, color=PAL["green"], ls=":", lw=1.4, label=f"Recall Ceiling ({ceil_p:.1f} c)")
ax3.set_xticks(k_grid); ax3.set_xlabel("Question Budget K")
ax3.set_ylabel("Positive Pitch MAE (cents, lower is better)")
ax3.set_title("C. Pitch Budget Curve (498 v64 Records)", loc="left")
ax3.legend(loc="upper right", fontsize=7.6)

save_fig(fig, "story_fig10_aic_harm_reduction_and_budget_curves.png")
''')


CELL_FIG11 = dedent('''\
# Figure 11: Leave-One-Singer-Out Calibration & Safe Span Repair Rollback
fig = plt.figure(figsize=(14.5, 5.6))
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.25], wspace=0.26)
fig.suptitle("Figure 11: Leave-One-Singer-Out Uncertainty Calibration & Post-Render-Verified Rollback",
             fontsize=13.8, fontweight="bold", color=PAL["ink"], y=1.02)

def plot_rel(ax, cal_obj, title):
    raw_bins = [b for b in cal_obj["raw"]["bins"] if b["mean_pred"] is not None]
    cal_bins = [b for b in cal_obj["calibrated_loo"]["bins"] if b["mean_pred"] is not None]
    ax.plot([0, 1], [0, 1], color=PAL["gray"], ls="--", lw=1.2, label="Perfect Calibration")
    ax.plot([b["mean_pred"] for b in raw_bins], [b["empirical_freq"] for b in raw_bins],
            marker="o", color=PAL["red"], lw=1.8, label=f"Raw (ECE={cal_obj['raw']['ece']:.3f})")
    ax.plot([b["mean_pred"] for b in cal_bins], [b["empirical_freq"] for b in cal_bins],
            marker="s", color=PAL["teal"], lw=2.0, label=f"LOO Calibrated (ECE={cal_obj['calibrated_loo']['ece']:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted Probability"); ax.set_ylabel("Observed Empirical Frequency")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", fontsize=8.0)

ax1 = fig.add_subplot(gs[0, 0])
plot_rel(ax1, aic_eval["vocadito"]["boundary_calibration"], "A1. Boundary Calibration (n=581)")

ax2 = fig.add_subplot(gs[0, 1])
plot_rel(ax2, aic_eval["v64_pitch"]["pitch_calibration"], "A2. Pitch Calibration (n=3,097)")

# Panel B: Safe Span Repair Step-by-Step Diagram
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_title("B. Safe Span Repair & Auto-Rollback", loc="left", pad=8)
steps_r = [
    (0.80, "1. User Confirms 'Centred' Span", "Never edits unconfirmed or 'Free/Vibrato' spans", PAL["sky"], PAL["blue"]),
    (0.60, "2. Bounded Shift (<= 35 cents cap)", "Prevents unnatural robotic pitch jumps", PAL["teal_soft"], PAL["teal"]),
    (0.40, "3. 25 ms Cosine Crossfade & RMS Match", "Zero clicks or volume dips at span edges", PAL["amber_soft"], PAL["amber"]),
    (0.20, "4. Post-Render PESTO Re-Check", "Re-measure rendered audio against target", PAL["purple_soft"], PAL["purple"]),
    (0.01, "5. Keep or Automatic Rollback", "Keep ONLY if error drops >=25% or <=12 c; else revert!", PAL["green_soft"], PAL["green"]),
]
for y0, stitle, sbody, fc, ec in steps_r:
    add_box(ax3, 0.04, y0, 0.92, 0.15, stitle, sbody, fc=fc, ec=ec, title_size=8.6, body_size=7.6)
for y_top in (0.80, 0.60, 0.40, 0.20):
    add_arrow(ax3, 0.50, y_top, 0.50, y_top - 0.04, color=PAL["navy"], lw=1.4, ms=10)
ax3.set_xlim(0, 1); ax3.set_ylim(-0.02, 1.02); ax3.axis("off")

save_fig(fig, "story_fig11_calibration_and_safe_rollback.png")
''')


CELL_FIG12 = dedent('''\
# Figure 12: 8-Screen Web App Flow, Handoff Contract & R-3 Downstream Chords
fig = plt.figure(figsize=(14.5, 6.2))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1.0], wspace=0.22)
fig.suptitle("Figure 12 (Act VII): 8-Screen Web App, Handoff Contract v0.2 & R-3 Downstream Chords",
             fontsize=13.8, fontweight="bold", color=PAL["ink"], y=1.02)

# Panel A: 8-Screen Web App Flow
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_title("A. 8-Screen Starlette/HTML Web App (Run-Component1.ps1, Port 8505)", loc="left", pad=8)
screens = [
    ("1. Welcome", "Privacy & 24h\\nauto-purge"),
    ("2. Room Check", "2.5 s noise\\nfloor check"),
    ("3. Record / Load", "AudioWorklet\\npure PCM WAV"),
    ("4. Gatekeeper", "Accept or located\\nre-record tip"),
    ("5. Confirm Intent", "Keys 1 / 2 / S\\nA/B audio clips"),
    ("6. Singing Score", "Vibrato-safe\\n0–100% feedback"),
    ("7. Safe Repair", "Post-render\\nverified spans"),
    ("8. Export", "accepted.wav +\\nsidecar.json"),
]
for idx, (st, sb) in enumerate(screens):
    row = idx // 4
    col = idx % 4
    x0 = 0.02 + col * 0.245
    y0 = 0.55 if row == 0 else 0.14
    fc = PAL["sky"] if idx in (3, 4, 6, 7) else PAL["card"]
    ec = PAL["blue"] if idx in (3, 4, 6, 7) else PAL["border"]
    add_box(ax1, x0, y0, 0.22, 0.34, st, sb, fc=fc, ec=ec, title_size=8.6, body_size=7.6)
    if col < 3:
        add_arrow(ax1, x0 + 0.22, y0 + 0.17, x0 + 0.245, y0 + 0.17, ms=9)
add_arrow(ax1, 0.87, 0.55, 0.13, 0.48, color=PAL["navy"], lw=1.2, ms=9)
ax1.text(0.50, 0.03, "Live Contract (bpdr_studio_handoff/0.2): accepted.wav + sidecar.json | Proposal: intent_map + trust_curve (heuristic)",
         ha="center", fontsize=8.0, fontweight="bold", color=PAL["navy"])
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")

# Panel B: R-3 Downstream Chord Agreement (from downstream_harmony_impact.json)
ax2 = fig.add_subplot(gs[0, 1])
ca = harmony_impact["chord_agreement_with_A1_chords"]
methods_h = ["pYIN 4096\\nBaseline", "PESTO\\nNote Track", "FastTNet\\nstudio_v1", "studio_v1 +\\nAIC K=3 Oracle"]
keys_h = ["pyin_4096", "pesto_notes_from_track", "studio_v1", "studio_v1_aic_k3_oracle"]
vals_c = [ca[k][0] for k in keys_h]
lo_c = [ca[k][0] - ca[k][1] for k in keys_h]
hi_c = [ca[k][2] - ca[k][0] for k in keys_h]

bars_c = ax2.bar(methods_h, vals_c, yerr=[lo_c, hi_c], capsize=5,
                 color=[PAL["gray"], PAL["amber"], PAL["blue"], PAL["teal"]], width=0.54, edgecolor=PAL["ink"], lw=0.8)
ax2.set_ylim(0, 0.82)
ax2.set_ylabel("Chord Agreement with A1 Reference")
ax2.set_title("B. R-3 Downstream Chords (39 Windows)", loc="left")
for b, v, hi_e in zip(bars_c, vals_c, hi_c):
    ax2.text(b.get_x() + b.get_width()/2, v + hi_e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax2.text(1.5, 0.72, "Paired diff CI crosses 0\\n(Awaits teammate sidecar adoption)",
         ha="center", fontsize=8.1, fontweight="bold", color=PAL["amber"],
         bbox=dict(boxstyle="round,pad=0.25", fc=PAL["amber_soft"], ec=PAL["amber"]))

save_fig(fig, "story_fig12_eight_screen_webapp_and_handoff.png")
''')


CELL_FIG13 = dedent('''\
# Figure 13: Complete Experiment Scorecard Matrix
fig, ax = plt.subplots(figsize=(14.5, 7.2))
ax.set_title("Figure 13: Master Experiment Scorecard — Every Major Trial & Its Honest Outcome",
             fontsize=14, fontweight="bold", color=PAL["ink"], pad=12)

experiments = [
    ("v1–v42 Short-Note Geometry", "Oct 2026", "Oracle ref gives 8.6 c (294/445); blind snaps 33% false edits", "Diagnostic Insight", PAL["amber_soft"], PAL["amber"]),
    ("v64 498-Pair Dataset", "Oct-Nov", "Curated split/merge/jitter benchmark + 53 untouched originals", "Adopted in System", PAL["green_soft"], PAL["green"]),
    ("v70–v79 4-Family Blind Repair", "Nov 6", "Transformer/ExtraTrees/TCN/GRU tie ~10% (AUROC 0.63)", "Failed / Rejected", PAL["red_soft"], PAL["red"]),
    ("Candidate R2 (12/12 Control)", "Nov 17", "1.5855x weight-matched: 12/12 healthy, all 3 arms FAIL gate", "Failed / Rejected", PAL["red_soft"], PAL["red"]),
    ("Frame & Norm Confounds", "Nov 10-12", "4096->2048 explains 88% clean gap; PESTO wins +0.086 at 0 dB", "Diagnostic Insight", PAL["amber_soft"], PAL["amber"]),
    ("R1 Note-Centre Estimator", "Nov 13", "0.2 s rolling median (17.9 c) beats learned (25.1 c); NO-GO shift", "Failed / Rejected", PAL["red_soft"], PAL["red"]),
    ("FastTNet studio_v1 (47k)", "Nov 13-18", "0.631 Note F1 (+0.145 vs PESTO), stable under timing jitter", "Adopted in System", PAL["green_soft"], PAL["green"]),
    ("FastTNet v2–v5 (Humming Twist)", "Nov 19-20", "v5 hits 0.804 on HumTrans humming, drops to 0.576 on Vocadito", "Diagnostic Insight", PAL["amber_soft"], PAL["amber"]),
    ("4-View BPDR (120k) + Evaluator", "Nov 21-24", "Ref-conditioned merge MAE 39.86->9.28 c; vibrato-safe grader", "Adopted in System", PAL["green_soft"], PAL["green"]),
    ("AIC v0.2 + Safe Span Repair", "Nov 22-24", "H-I3 harm 92.8%->19.6%/0.0%; LOO ECE 0.026/0.018; auto-rollback", "Adopted in System", PAL["green_soft"], PAL["green"]),
    ("R-3 Downstream Chords", "Nov 23", "pYIN 0.479 vs studio_v1 0.510 (CI crosses 0; needs sidecar adoption)", "Diagnostic Insight", PAL["amber_soft"], PAL["amber"]),
]

for idx, (ename, edate, efinding, estatus, fc, ec) in enumerate(experiments):
    y = 0.90 - idx * 0.082
    ax.add_patch(FancyBboxPatch((0.02, y), 0.96, 0.068, boxstyle="round,pad=0.005,rounding_size=0.01",
                                facecolor=fc, edgecolor=ec, lw=1.2))
    ax.text(0.035, y + 0.034, ename, ha="left", va="center", fontsize=8.8, fontweight="bold", color=PAL["ink"])
    ax.text(0.28, y + 0.034, edate, ha="center", va="center", fontsize=8.2, color=PAL["muted"])
    ax.text(0.35, y + 0.034, efinding, ha="left", va="center", fontsize=8.3, color=PAL["ink"])
    ax.text(0.965, y + 0.034, estatus.upper(), ha="right", va="center", fontsize=8.0, fontweight="bold", color=ec)

ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
save_fig(fig, "story_fig13_complete_experiment_scorecard.png")
''')


CELL_FIG14 = dedent('''\
# Figure 14: Viva Claims Traffic-Light Poster & Completion Gauge
fig = plt.figure(figsize=(14.5, 6.8))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.55, 1.0], wspace=0.20)
fig.suptitle("Figure 14: Viva Claims Traffic-Light Guide (Claims Ledger) & Remaining Roadmap",
             fontsize=14, fontweight="bold", color=PAL["ink"], y=0.99)

# Left: Green / Amber / Red Traffic Light Poster
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_title("A. What We May & May Not Claim (Strict Claims Ledger)", loc="left", pad=8)
add_box(ax1, 0.02, 0.67, 0.96, 0.28, "GREEN — Safe to Claim (Measured & Verified)",
        "• Do-No-Harm Gatekeeper: 0/96 false rejections + located clipping/silence/speech tips\\n"
        "• FastTNet studio_v1: 0.631 Note F1 (+0.145 vs PESTO) & +0.050 jitter stability\\n"
        "• Honest Negative: Blind micro-pitch repair is information-limited (AUROC 0.63, R2 FAIL)",
        fc=PAL["green_soft"], ec=PAL["green"], title_size=9.4, body_size=8.1, align="left")
add_box(ax1, 0.02, 0.35, 0.96, 0.28, "AMBER — Claim Only With Stated Limits",
        "• ~80% of the +0.145 Note F1 gain comes from segment-median rule + heuristic edges\\n"
        "• AIC v0.2 harm reduction (92.8% -> 19.6%/0.0%) is simulated; needs human pilot\\n"
        "• Frame-length gain (4096->2048) & room-check (-55/-40 dB) are dev-only / untested",
        fc=PAL["amber_soft"], ec=PAL["amber"], title_size=9.4, body_size=8.1, align="left")
add_box(ax1, 0.02, 0.03, 0.96, 0.28, "RED — DO NOT CLAIM (Forbidden)",
        "• Do NOT claim Transformer blindly repairs pitch, or BPDR beat R2 controls\\n"
        "• Do NOT claim '+110%' Note F1 or '0% harmful distortion, guaranteed'\\n"
        "• Do NOT claim EIG beats lowest-confidence, or trust_curve is calibrated / chords improved",
        fc=PAL["red_soft"], ec=PAL["red"], title_size=9.4, body_size=8.1, align="left")
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")

# Right: Completion Gauge [V] vs [P]
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title("B. Component 1 Readiness & Open Roadmap", loc="left", pad=8)
add_box(ax2, 0.04, 0.54, 0.92, 0.40, "[V] Verified Complete (Dev + Studio)",
        "• Honest negative blind-repair proof (v70–v79, R2)\\n"
        "• Do-No-Harm Gatekeeper + FastTNet v1 (47k)\\n"
        "• 4-View BPDR (120k) + Vibrato-Safe Evaluator\\n"
        "• AIC v0.2 calibration + Safe Span Rollback\\n"
        "• 8-Screen Web App + Sidecar v0.2 Contract",
        fc=PAL["green_soft"], ec=PAL["green"], title_size=9.2, body_size=8.0, align="left")
add_box(ax2, 0.04, 0.06, 0.92, 0.42, "[P] Pending / Open Research Items",
        "• R-1: Real-room noise threshold validation\\n"
        "• R-2: Calibrate trust_curve empirically\\n"
        "• R-4: Teammate adoption of sidecar/intent_map\\n"
        "• Confirmatory Splits: HumTrans M03–M05, VALID/TEST\\n"
        "• Ethics-approved human singer pilot study",
        fc=PAL["sky"], ec=PAL["blue"], title_size=9.2, body_size=8.0, align="left")
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")

save_fig(fig, "story_fig14_claims_traffic_light_and_roadmap.png")
''')


FIG_CELLS = [
    ("1. Units & Concepts Primer", CELL_FIG01),
    ("2. Project Pipeline & 7-Act Journey Map", CELL_FIG02),
    ("3. Act I: Blind-Repair Brick Wall", CELL_FIG03),
    ("4. Act II: Candidate R2 Courtroom Verdict", CELL_FIG04),
    ("5. Act III: Studio Gatekeeper & Confounds", CELL_FIG05),
    ("6. FastTNet Architecture Blueprint", CELL_FIG06),
    ("7. Vocadito Step-by-Step Climb & Stability", CELL_FIG07),
    ("8. Humming-vs-Singing Domain Twist & Live Trace", CELL_FIG08),
    ("9. BPDR 4-View Gate & Dual-Mode Evaluator", CELL_FIG09),
    ("10. AIC v0.2 Harm Reduction & Budget Curves", CELL_FIG10),
    ("11. LOO Calibration & Safe Span Rollback", CELL_FIG11),
    ("12. 8-Screen Web App & Handoff Contract", CELL_FIG12),
    ("13. Complete Experiment Scorecard", CELL_FIG13),
    ("14. Claims Traffic-Light & Remaining Roadmap", CELL_FIG14),
]


def build_notebook() -> Path:
    """Create the Jupyter notebook at NB_PATH."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Component 1: From-Zero Visual Story Charts\n\n"
            "This notebook loads the real saved benchmark JSONs in `BPDR_Workspace/`, runs live "
            "`FastTNet` and `BPDRRepairTransformer` inference on `datasets/vocadito/Audio/vocadito_1.wav`, "
            "and generates all **14 high-DPI (200 DPI) beginner-friendly story figures** in "
            "`BPDR_Workspace/deliverables/story_figures/`."
        ),
        nbf.v4.new_markdown_cell("## 1. Environment & Plot Styling Setup"),
        nbf.v4.new_code_cell(CELL_SETUP),
        nbf.v4.new_markdown_cell("## 2. Load Real Saved Benchmark & Evidence JSONs"),
        nbf.v4.new_code_cell(CELL_LOAD_DATA),
        nbf.v4.new_markdown_cell("## 3. Live `FastTNet` & `BPDRRepairTransformer` Inference on `vocadito_1.wav`"),
        nbf.v4.new_code_cell(CELL_LIVE_INFERENCE),
    ]
    for title, code in FIG_CELLS:
        cells.append(nbf.v4.new_markdown_cell(f"### Figure {title}"))
        cells.append(nbf.v4.new_code_cell(code))

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    DELIV.mkdir(parents=True, exist_ok=True)
    with NB_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook: {NB_PATH}")
    return NB_PATH


def execute_and_export(py_exe: str) -> None:
    """Execute the notebook in-place using py_exe's kernel and export to HTML via jupyter nbconvert."""
    import json
    import tempfile

    env = os.environ.copy()
    env["PYTHONPATH"] = str(WS / "source")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    with tempfile.TemporaryDirectory() as tmp_jup:
        kdir = Path(tmp_jup) / "kernels" / "python3"
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "kernel.json").write_text(
            json.dumps({
                "argv": [py_exe, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Python 3 (.venv)",
                "language": "python",
                "env": {"PYTHONPATH": str(WS / "source")},
            }),
            encoding="utf-8",
        )
        env["JUPYTER_PATH"] = tmp_jup
        env["JUPYTER_DATA_DIR"] = tmp_jup

        cmd_exec = [
            py_exe, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute", "--inplace",
            "--ExecutePreprocessor.timeout=600",
            str(NB_PATH),
        ]
        print("Executing notebook:", " ".join(cmd_exec))
        subprocess.run(cmd_exec, check=True, env=env, cwd=str(REPO_ROOT))

        cmd_html = [
            py_exe, "-m", "jupyter", "nbconvert",
            "--to", "html",
            str(NB_PATH),
            "--output", HTML_PATH.name,
            "--output-dir", str(DELIV),
        ]
        print("Exporting HTML:", " ".join(cmd_html))
        subprocess.run(cmd_html, check=True, env=env, cwd=str(REPO_ROOT))
        print(f"Exported HTML: {HTML_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and execute Component 1 visual story notebook.")
    parser.add_argument("--no-exec", action="store_true", help="Only write the .ipynb file without executing.")
    args = parser.parse_args()

    build_notebook()
    if not args.no_exec:
        execute_and_export(sys.executable)


if __name__ == "__main__":
    main()
