"""Phase 4 v2.1 Confirmatory Evaluation, Mode 2 Drift Benchmark, Cross-Domain Eval & Publication Figures."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))
sys.path.insert(0, str(BPDR_STS_ROOT / "tools"))

from bpdr_sts import (  # noqa: E402
    classify_vocal_input,
    compute_plateau_fraction,
    evaluate_musicalization,
    extract_disentangled_prosody,
    extract_f0_independent,
    musicalize_waveform,
    plan_heuristic_musical_targets,
    sha256_file,
)
from bpdr_sts.dataset import extract_paired_alignment_example  # noqa: E402
from bpdr_sts.downstream import evaluate_downstream_harmony  # noqa: E402
from bpdr_sts.drift_repair import unwarp_global_pitch_drift  # noqa: E402
from bpdr_sts.gate import estimate_global_pitch_drift  # noqa: E402
from bpdr_sts.genre_profiles import get_genre_profile  # noqa: E402
from bpdr_sts.metrics import compute_whisper_wer, paired_significance_test  # noqa: E402
from bpdr_sts.models import build_model, predictions_to_target_spans, spans_to_feature_tensors  # noqa: E402
from bpdr_sts.pipeline import process_vocal_file  # noqa: E402
from bpdr_sts.vocoder import available_backends  # noqa: E402
from serve_review import render_vocal_with_chords  # noqa: E402


def _load_mono(path: Path, max_s: Optional[float] = None) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = np.asarray(x, dtype=np.float32)
    if max_s is not None and len(x) > int(round(max_s * sr)):
        x = x[: int(round(max_s * sr))]
    return x, int(sr)


def _bootstrap_ci(vals: List[Optional[float]], n_boot: int = 2000, seed: int = 339) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None, "n": 0}
    arr = np.array(clean, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = float(np.mean(arr[idx]))
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
        "n": int(n),
    }


def _load_model_ckpt(arch: str, ckpt_path: Path) -> torch.nn.Module:
    mdl = build_model(arch)
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    mdl.load_state_dict(sd)
    mdl.eval()
    return mdl


def _resolve_phase2c_checkpoints() -> Tuple[Dict[str, Path], str, Dict[str, Any]]:
    p2c_dir = BPDR_STS_ROOT / "results" / "phase2c"
    p2c_json_path = p2c_dir / "phase2c_multiseed_results.json"
    p2c_data: Dict[str, Any] = {}
    if p2c_json_path.is_file():
        p2c_data = json.loads(p2c_json_path.read_text(encoding="utf-8"))

    winning_arch = str(
        p2c_data.get("winning_arch")
        or p2c_data.get("best_bpdr_arch")
        or p2c_data.get("winner_arch")
        or "bpdr_cnn_bigru"
    ).strip().lower()

    def _pick_best_for_arch(arch: str) -> Path:
        # Check explicit mapping in p2c_data if present
        best_map = p2c_data.get("best_checkpoints") or p2c_data.get("best_per_arch") or {}
        if isinstance(best_map, dict) and arch in best_map:
            entry = best_map[arch]
            p_str = entry.get("checkpoint") if isinstance(entry, dict) else str(entry)
            if p_str:
                cand = Path(p_str)
                if not cand.is_absolute():
                    cand = BPDR_STS_ROOT / cand
                if cand.is_file():
                    return cand

        # Check per_seed_runs dict or runs list for lowest val_loss
        per_seed = p2c_data.get("per_seed_runs") or {}
        runs = per_seed.get(arch, []) if isinstance(per_seed, dict) else (p2c_data.get("runs") or [])
        best_run = None
        best_loss = float("inf")
        if isinstance(runs, list):
            for r in runs:
                if isinstance(r, dict) and str(r.get("arch", "")).lower() == arch:
                    vl = float(r.get("best_val_loss", r.get("val_loss", float("inf"))))
                    if vl < best_loss:
                        best_loss = vl
                        best_run = r
        if best_run is not None:
            for k in ("checkpoint", "checkpoint_path", "path"):
                if best_run.get(k):
                    cand = Path(best_run[k])
                    if not cand.is_absolute():
                        cand = BPDR_STS_ROOT / cand
                    if cand.is_file():
                        return cand
            if best_run.get("seed") is not None:
                cand = p2c_dir / f"{arch}_seed{best_run['seed']}.pt"
                if cand.is_file():
                    return cand

        # Fallback: standard filenames
        for fname in (
            f"{arch}_best_v2_1.pt",
            "entangled_best_v2_1.pt" if arch == "entangled" else "",
            "bpdr_best_v2_1.pt" if arch == winning_arch else "",
            f"{arch}_seed339.pt",
        ):
            if fname and (p2c_dir / fname).is_file():
                return p2c_dir / fname
        raise FileNotFoundError(f"Could not resolve Phase 2c checkpoint for arch={arch} in {p2c_dir}")

    ckpts = {
        "entangled": _pick_best_for_arch("entangled"),
        "bpdr_bigru": _pick_best_for_arch("bpdr_bigru"),
        "bpdr_cnn_bigru": _pick_best_for_arch("bpdr_cnn_bigru"),
    }
    return ckpts, winning_arch, p2c_data


def _inject_linear_drift_parselmouth(
    audio: np.ndarray,
    sr: int,
    drift_cents: float,
    fmin: float = 65.0,
    fmax: float = 880.0,
) -> np.ndarray:
    """Apply a smooth synthetic linear pitch drift (0c at start -> drift_cents at end) via Praat TD-PSOLA."""
    import parselmouth
    from parselmouth.praat import call

    x64 = np.asarray(audio, dtype=np.float64).reshape(-1)
    dur = len(x64) / float(sr)
    snd = parselmouth.Sound(x64, sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", 0.01, float(fmin), float(fmax))
    orig_pt = call(manip, "Extract pitch tier")
    n_pts = int(call(orig_pt, "Get number of points"))
    if n_pts < 2:
        return audio.astype(np.float32)

    t_first = float(call(orig_pt, "Get time from index", 1))
    t_last = float(call(orig_pt, "Get time from index", n_pts))
    span = max(t_last - t_first, 0.1)

    new_pt = call("Create PitchTier", "synthetic_drift", 0.0, dur)
    for idx in range(1, n_pts + 1):
        t_pt = float(call(orig_pt, "Get time from index", idx))
        f_pt = float(call(orig_pt, "Get value at index", idx))
        if not np.isfinite(f_pt) or f_pt <= 0:
            continue
        frac = float(np.clip((t_pt - t_first) / span, 0.0, 1.0))
        d_c = drift_cents * frac
        f_new = float(np.clip(f_pt * (2.0 ** (d_c / 1200.0)), fmin, fmax))
        call(new_pt, "Add point", t_pt, f_new)

    call([manip, new_pt], "Replace pitch tier")
    res = call(manip, "Get resynthesis (overlap-add)")
    y = np.asarray(res.values[0], dtype=np.float32)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.98:
        y = (y * (0.98 / peak)).astype(np.float32)
    return y


def _run_mode2_drift_benchmark(
    voc_tracks: List[Path],
    samples_dir: Path,
    n_tracks: int = 10,
    drift_levels: Tuple[float, ...] = (-180.0, -120.0, 120.0, 180.0),
) -> Dict[str, Any]:
    """Apply synthetic gradual pitch drift to clean Vocadito tracks and measure Mode 2 recovery."""
    # Select first n_tracks Vocadito recordings that start cleanly with low baseline drift (< 40c)
    selected: List[Tuple[Path, np.ndarray, int]] = []
    for wav in voc_tracks:
        x, sr = _load_mono(wav, max_s=15.0)
        t, f0, v, _ = extract_f0_independent(x, sr)
        base_drift = abs(float(estimate_global_pitch_drift(t, f0, v)))
        plat = float(compute_plateau_fraction(t, f0, v))
        if plat >= 0.30 and base_drift < 40.0 and len(x) >= int(sr * 4.0):
            selected.append((wav, x, sr))
        if len(selected) >= n_tracks:
            break

    rows: List[Dict[str, Any]] = []
    saved_demo = False
    for wav, x, sr in selected:
        for d_target in drift_levels:
            drifted = _inject_linear_drift_parselmouth(x, sr, d_target)
            t_d, f0_d, v_d, _ = extract_f0_independent(drifted, sr)
            repaired, rep = unwarp_global_pitch_drift(drifted, sr, t_d, f0_d, v_d)
            if (not saved_demo) and abs(d_target - 120.0) < 1e-3 and rep.get("applied", False):
                sf.write(samples_dir / "mode2_drifted_120c.wav", drifted, sr, subtype="PCM_24")
                sf.write(samples_dir / "mode2_repaired_120c.wav", repaired, sr, subtype="PCM_24")
                saved_demo = True
            rows.append({
                "track": wav.name,
                "injected_drift_cents": float(d_target),
                "measured_before_cents": rep["drift_before_cents"],
                "residual_after_cents": rep["drift_after_cents"],
                "abs_before_cents": round(abs(float(rep["drift_before_cents"])), 2),
                "abs_after_cents": round(abs(float(rep["drift_after_cents"])), 2),
                "applied": bool(rep.get("applied", False)),
                "rolled_back": bool(rep.get("rolled_back", False)),
            })

    by_level = {}
    for d_target in drift_levels:
        sub = [r for r in rows if abs(r["injected_drift_cents"] - d_target) < 1e-3]
        by_level[f"{d_target:+.0f}c"] = {
            "n": len(sub),
            "mean_abs_before_cents": round(float(np.mean([r["abs_before_cents"] for r in sub])), 2) if sub else None,
            "mean_abs_after_cents": round(float(np.mean([r["abs_after_cents"] for r in sub])), 2) if sub else None,
            "std_abs_after_cents": round(float(np.std([r["abs_after_cents"] for r in sub])), 2) if sub else None,
            "applied_rate": round(float(np.mean([1.0 if r["applied"] else 0.0 for r in sub])), 4) if sub else 0.0,
        }

    mean_before = float(np.mean([r["abs_before_cents"] for r in rows])) if rows else 0.0
    mean_after = float(np.mean([r["abs_after_cents"] for r in rows])) if rows else 0.0
    applied_rate = float(np.mean([1.0 if r["applied"] else 0.0 for r in rows])) if rows else 0.0
    return {
        "n_tracks": len(selected),
        "n_trials": len(rows),
        "drift_levels_cents": list(drift_levels),
        "mean_abs_drift_before_cents": round(mean_before, 2),
        "mean_abs_drift_after_cents": round(mean_after, 2),
        "passes_25c_target": bool(mean_after < 25.0),
        "repair_applied_rate": round(applied_rate, 4),
        "by_level": by_level,
        "trials": rows,
    }


def _run_cross_domain_eval(voc_tracks: List[Path], bpdr_ckpt: Path, winning_arch: str) -> Dict[str, Any]:
    """Zero-shot cross-domain eval: studio speech, HumTrans humming, and Vocadito 40-track do-no-harm."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)

        # 1. Studio Speech (speech.wav, speech_noise.wav)
        studio_rows = []
        for fname in ("speech.wav", "speech_noise.wav"):
            p = WORKSPACE / "results" / "studio" / "examples" / fname
            if not p.is_file():
                continue
            res = process_vocal_file(p, tmp_root / f"studio_{p.stem}", checkpoint_path=bpdr_ckpt, arch=winning_arch, max_s=15.0)
            wer = None
            if res.get("accepted_audio"):
                xo, sr = _load_mono(p, max_s=15.0)
                xs, _ = _load_mono(Path(res["accepted_audio"]))
                wer = compute_whisper_wer(xo, xs, sr)
            studio_rows.append({
                "file": fname,
                "status": res["status"],
                "harmonizability_before": res["harmonizability_score_before"],
                "harmonizability_after": res["harmonizability_score_after"],
                "plateau_before": res["gate"]["plateau_fraction"],
                "plateau_after": res["metrics"]["plateau_fraction_after"] if res.get("metrics") else res["gate"]["plateau_fraction"],
                "mfcc_cosine": res["metrics"]["mfcc_cosine_similarity"] if res.get("metrics") else 1.0,
                "whisper_wer": wer,
                "latency_s": res["latency_s"],
            })

        # 2. HumTrans Humming subset (up to 12 tracks across dev + train)
        hum_dir = WORKSPACE / "datasets" / "humtrans" / "subset"
        hum_wavs = sorted(hum_dir.rglob("*.wav"))[:12] if hum_dir.is_dir() else []
        hum_statuses: Dict[str, int] = {}
        hum_hb, hum_ha = [], []
        for hw in hum_wavs:
            res = process_vocal_file(hw, tmp_root / f"hum_{hw.stem}", checkpoint_path=bpdr_ckpt, arch=winning_arch, max_s=15.0)
            st = res["status"]
            hum_statuses[st] = hum_statuses.get(st, 0) + 1
            hum_hb.append(res["harmonizability_score_before"])
            hum_ha.append(res["harmonizability_score_after"])

        # 3. Vocadito 40 tracks do-no-harm
        voc_statuses: Dict[str, int] = {}
        voc_lats = []
        voc_diffs = []
        for vw in voc_tracks:
            res = process_vocal_file(vw, tmp_root / f"voc_{vw.stem}", checkpoint_path=bpdr_ckpt, arch=winning_arch, max_s=20.0)
            st = res["status"]
            voc_statuses[st] = voc_statuses.get(st, 0) + 1
            voc_lats.append(res["latency_s"])
            if "passthrough_max_abs_diff" in res:
                voc_diffs.append(res["passthrough_max_abs_diff"])

    return {
        "studio_speech": studio_rows,
        "humtrans": {
            "n_tracks": len(hum_wavs),
            "status_counts": hum_statuses,
            "mean_harmonizability_before": round(float(np.mean(hum_hb)), 2) if hum_hb else None,
            "mean_harmonizability_after": round(float(np.mean(hum_ha)), 2) if hum_ha else None,
        },
        "vocadito": {
            "n_tracks": len(voc_tracks),
            "status_counts": voc_statuses,
            "mode1_max_abs_diff": round(float(max(voc_diffs)), 8) if voc_diffs else None,
            "latency_p50_s": round(float(np.percentile(voc_lats, 50)), 4) if voc_lats else None,
            "latency_p95_s": round(float(np.percentile(voc_lats, 95)), 4) if voc_lats else None,
            "latency_max_s": round(float(np.max(voc_lats)), 4) if voc_lats else None,
            "passes_30s_nfr": bool(max(voc_lats) < 30.0) if voc_lats else True,
        },
    }


def _generate_figures(
    fig_dir: Path,
    samples_dir: Path,
    p2c_data: Dict[str, Any],
    summary: Dict[str, Any],
    wilcoxon_stats: Dict[str, Any],
    drift_bench: Dict[str, Any],
    winning_arch: str,
) -> List[str]:
    """Generate 3 publication-ready 300 DPI PNG + PDF figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
    })
    created = []

    # FIGURE 1: F0 Contour Before vs After (test_0)
    raw_p = samples_dir / "test_0_raw_speech.wav"
    syn_p = samples_dir / "test_0_bpdr_sts.wav"
    if raw_p.is_file() and syn_p.is_file():
        xr, sr = _load_mono(raw_p, max_s=8.0)
        xs, _ = _load_mono(syn_p, max_s=10.0)
        tr, f0r, vr, _ = extract_f0_independent(xr, sr)
        ts, f0s, vs, _ = extract_f0_independent(xs, sr)
        mr = np.where(vr & (f0r > 0), 69.0 + 12.0 * np.log2(np.where(vr & (f0r > 0), f0r, 440.0) / 440.0), np.nan)
        ms = np.where(vs & (f0s > 0), 69.0 + 12.0 * np.log2(np.where(vs & (f0s > 0), f0s, 440.0) / 440.0), np.nan)

        fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=False)
        axes[0].plot(tr, mr, color="#64748b", linewidth=1.6, label="Raw Spoken Input (gliding prosody)")
        axes[0].set_title(f"(A) Raw Spoken Input F0 Contour — NUS-48E Unseen Test (Plateau={compute_plateau_fraction(tr, f0r, vr):.2f})")
        axes[0].set_ylabel("Pitch (MIDI semitones)")
        axes[0].legend(loc="upper right")

        axes[1].plot(ts, ms, color="#0284c7", linewidth=1.8, label=f"BPDR-STS v2.1 ({winning_arch}) Stepped Melody")
        med_s = float(np.nanmedian(ms)) if np.any(np.isfinite(ms)) else 60.0
        for deg in (-5, -3, 0, 2, 4, 5, 7, 9, 12):
            axes[1].axhline(round(med_s) + deg, color="#94a3b8", linestyle=":", linewidth=0.7, alpha=0.5)
        axes[1].set_title(f"(B) BPDR-STS v2.1 Musicalized Output — Register Lift + Stepped Diatonic Plateaus (Plateau={compute_plateau_fraction(ts, f0s, vs):.2f})")
        axes[1].set_xlabel("Time (seconds)")
        axes[1].set_ylabel("Pitch (MIDI semitones)")
        axes[1].legend(loc="upper right")

        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(fig_dir / f"fig1_f0_contour_before_after.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        created.append("fig1_f0_contour_before_after")

    # FIGURE 2: Multi-Seed Architecture Comparison + Mode 2 Drift Recovery
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: Phase 2c 3-seed validation loss / pitch MAE
    agg = p2c_data.get("summary_mean_std") or p2c_data.get("summary_by_arch") or p2c_data.get("aggregates") or {}
    archs = ["entangled", "bpdr_bigru", "bpdr_cnn_bigru"]
    labels_a = ["Entangled\nBiGRU", "BPDR\nBiGRU", "BPDR\nCNN-BiGRU"]
    p_means, p_stds = [], []
    d_means, d_stds = [], []
    for a in archs:
        info = agg.get(a, {})
        pm = info.get("pitch_mae_mean") if isinstance(info.get("pitch_mae_mean"), (int, float)) else (info.get("pitch_mae", {}).get("mean") if isinstance(info.get("pitch_mae"), dict) else 0.0)
        ps = info.get("pitch_mae_std") if isinstance(info.get("pitch_mae_std"), (int, float)) else (info.get("pitch_mae", {}).get("std") if isinstance(info.get("pitch_mae"), dict) else 0.0)
        dm = info.get("dur_mae_mean") if isinstance(info.get("dur_mae_mean"), (int, float)) else (info.get("dur_mae", {}).get("mean") if isinstance(info.get("dur_mae"), dict) else 0.0)
        ds = info.get("dur_mae_std") if isinstance(info.get("dur_mae_std"), (int, float)) else (info.get("dur_mae", {}).get("std") if isinstance(info.get("dur_mae"), dict) else 0.0)
        p_means.append(float(pm or 0.0))
        p_stds.append(float(ps or 0.0))
        d_means.append(float(dm or 0.0))
        d_stds.append(float(ds or 0.0))

    x_pos = np.arange(len(archs))
    w = 0.36
    ax1.bar(x_pos - w / 2, p_means, w, yerr=p_stds, capsize=4, color="#38bdf8", label="Pitch MAE (st) ↓")
    ax1.bar(x_pos + w / 2, d_means, w, yerr=d_stds, capsize=4, color="#818cf8", label="Duration MAE ↓")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylabel("Validation MAE (3-seed mean ± std)")
    ax1.set_title("(A) Phase 2c Multi-Seed Architecture Comparison")
    ax1.legend()

    # Panel B: Mode 2 Controlled Drift Benchmark
    lvl_keys = list(drift_bench.get("by_level", {}).keys())
    bef_vals = [drift_bench["by_level"][k]["mean_abs_before_cents"] for k in lvl_keys]
    aft_vals = [drift_bench["by_level"][k]["mean_abs_after_cents"] for k in lvl_keys]
    aft_stds = [drift_bench["by_level"][k]["std_abs_after_cents"] for k in lvl_keys]
    x_d = np.arange(len(lvl_keys))
    ax2.bar(x_d - w / 2, bef_vals, w, color="#f87171", alpha=0.85, label="Drifted Input |Drift|")
    ax2.bar(x_d + w / 2, aft_vals, w, yerr=aft_stds, capsize=4, color="#34d399", label="Post-Mode-2 Residual")
    ax2.axhline(25.0, color="#0f172a", linestyle="--", linewidth=1.2, label="25 c Target Threshold")
    ax2.set_xticks(x_d)
    ax2.set_xticklabels(lvl_keys)
    ax2.set_ylabel("Absolute Global Pitch Drift (cents)")
    ax2.set_title(f"(B) Mode 2 Drift Un-Warping (n={drift_bench['n_tracks']} Vocadito Tracks)")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig2_multiseed_and_drift_recovery.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append("fig2_multiseed_and_drift_recovery")

    # FIGURE 3: Sealed NUS-48E Test 95% CIs & Downstream Harmony
    arms_plot = [a for a in ("raw_speech", "heuristic", "entangled", "bpdr_bigru", "bpdr_cnn_bigru", "bpdr_world") if a in summary]
    arm_labels = {
        "raw_speech": "Raw\nSpeech",
        "heuristic": "Heuristic",
        "entangled": "Entangled",
        "bpdr_bigru": "BPDR\nBiGRU",
        "bpdr_cnn_bigru": "BPDR\nCNN-BiGRU",
        "bpdr_world": "BPDR\nWORLD",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    xp = np.arange(len(arms_plot))
    bw = 0.26

    def _err(arm: str, key: str) -> Tuple[float, float, float]:
        d = summary[arm].get(key, {})
        m = float(d.get("mean") or 0.0)
        lo = max(0.0, m - float(d.get("ci95_lo") if d.get("ci95_lo") is not None else m))
        hi = max(0.0, float(d.get("ci95_hi") if d.get("ci95_hi") is not None else m) - m)
        return m, lo, hi

    for idx_m, (mkey, mlabel, col) in enumerate([
        ("plateau_fraction_after", "Plateau Fraction ↑", "#0284c7"),
        ("scale_adherence_after", "Scale Adherence ↑", "#10b981"),
        ("mfcc_cosine_similarity", "MFCC Timbre ↑", "#6366f1"),
    ]):
        vals = [_err(a, mkey)[0] for a in arms_plot]
        los = [_err(a, mkey)[1] for a in arms_plot]
        his = [_err(a, mkey)[2] for a in arms_plot]
        ax1.bar(xp + (idx_m - 1) * bw, vals, bw, yerr=[los, his], capsize=3, color=col, label=mlabel)

    ax1.set_xticks(xp)
    ax1.set_xticklabels([arm_labels.get(a, a) for a in arms_plot], fontsize=8.5)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Score [95% Bootstrap CI]")
    ax1.set_title("(A) Sealed NUS-48E Test (n=12): Singability & Timbre")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Downstream Chord-Tone Ratio & Mean Note Duration
    ct_vals, ct_lo, ct_hi = zip(*[_err(a, "downstream_chord_tone_ratio") for a in arms_plot])
    nd_vals, nd_lo, nd_hi = zip(*[_err(a, "downstream_mean_note_duration_s") for a in arms_plot])
    ax2.bar(xp - 0.18, ct_vals, 0.34, yerr=[ct_lo, ct_hi], capsize=3, color="#f59e0b", label="Pasan+Rahul Chord-Tone Ratio ↑")
    ax2.bar(xp + 0.18, nd_vals, 0.34, yerr=[nd_lo, nd_hi], capsize=3, color="#0ea5e9", label="Mean Note Duration (s) ↑")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([arm_labels.get(a, a) for a in arms_plot], fontsize=8.5)
    ax2.set_ylabel("Downstream Metric [95% CI]")
    p_plat = wilcoxon_stats.get("bpdr_best_vs_raw_speech", {}).get("plateau_fraction_after", {}).get("p_value")
    p_ct = wilcoxon_stats.get("bpdr_best_vs_raw_speech", {}).get("downstream_chord_tone_ratio", {}).get("p_value")
    ax2.set_title(f"(B) Downstream Harmony (Wilcoxon vs Raw: plat p={p_plat}, chord p={p_ct})")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_sealed_test_95ci_and_harmony.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append("fig3_sealed_test_95ci_and_harmony")

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 v2.1 Confirmatory Eval + Benchmarks + Figures.")
    parser.add_argument("--out-dir", default=str(BPDR_STS_ROOT / "results" / "phase4_v2_1"))
    args = parser.parse_args()

    decl_path = BPDR_STS_ROOT / "declarations" / "phase4_v2_1_confirmatory_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    ckpts, winning_arch, p2c_data = _resolve_phase2c_checkpoints()
    print(f"[Phase 4 v2.1] Winning arch: {winning_arch}")
    for k, v in ckpts.items():
        print(f"  ckpt[{k}] = {v}")

    models = {arch: _load_model_ckpt(arch, path) for arch, path in ckpts.items()}

    manifest_path = BPDR_STS_ROOT / "results" / "phase1" / "paired_corpora_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_recs = [r for r in manifest["records"] if r["split"] == "test"]
    test_singers = sorted({r["singer_id"] for r in test_recs})
    assert len(test_recs) == decl["expected_test_n"]
    assert test_singers == sorted(decl["expected_test_singers"])

    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = BPDR_STS_ROOT / "results" / "figures"

    has_world = bool(available_backends().get("world", False))
    arms = [a for a in decl["arms"] if (a != "bpdr_world" or has_world)]
    excerpt_s = float(decl["excerpt_max_s"])
    pop_prof = get_genre_profile("pop")

    arm_rows: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in arms}

    for idx, rec in enumerate(test_recs):
        sg_full, sr = _load_mono(Path(rec["sing_wav"]), max_s=None)
        sp_ex, _ = _load_mono(Path(rec["speech_wav"]), max_s=excerpt_s)

        t_ex, f0_ex, v_ex, _ = extract_f0_independent(sp_ex, sr)
        pros = extract_disentangled_prosody(sp_ex, sr, t_ex, f0_ex, v_ex)
        spans = pros["spans"]

        aligned = extract_paired_alignment_example(sp_ex, sg_full[: int(round(excerpt_s * 1.6 * sr))], sr)
        pair_map = {p["speech_span_id"]: p for p in aligned["alignment_pairs"]}

        if idx == 0:
            sf.write(samples_dir / "test_0_raw_speech.wav", sp_ex, sr, subtype="PCM_24")

        for arm in arms:
            t_start = time.perf_counter()
            if arm == "raw_speech":
                synth_x = sp_ex
                heur_t = plan_heuristic_musical_targets(spans, pros["speaker_median_hz"])
                m = evaluate_musicalization(sp_ex, sp_ex, sr, heur_t)
                dur_mae, pitch_mae = None, None
                wer = 0.0
            else:
                if arm == "heuristic":
                    targets = plan_heuristic_musical_targets(spans, pros["speaker_median_hz"], scale=pop_prof.scale)
                    backend = "parselmouth"
                else:
                    mdl_key = winning_arch if arm == "bpdr_world" else arm
                    backend = "world" if arm == "bpdr_world" else "parselmouth"
                    mdl = models[mdl_key]
                    xb, xp = spans_to_feature_tensors(spans, total_duration_s=len(sp_ex) / sr)
                    with torch.no_grad():
                        pd, pp, _ = mdl(torch.from_numpy(xb).unsqueeze(0), torch.from_numpy(xp).unsqueeze(0))
                    targets = predictions_to_target_spans(
                        spans,
                        pros["speaker_median_hz"],
                        pd[0].numpy(),
                        pp[0].numpy(),
                        scale=pop_prof.scale,
                        register_lift_st=pop_prof.register_lift_st,
                        max_dur_scale=pop_prof.max_dur_scale,
                        ablation_mode="full",
                    )

                dur_errs, pitch_errs = [], []
                for tgt in targets:
                    if tgt.span_id in pair_map:
                        ref = pair_map[tgt.span_id]
                        dur_errs.append(abs(tgt.duration_scale - ref["duration_ratio"]))
                        pred_semi = 12.0 * np.log2(tgt.target_f0_hz / pros["speaker_median_hz"])
                        pitch_errs.append(abs(pred_semi - ref["sing_rel_semitones"]))
                dur_mae = float(np.mean(dur_errs)) if dur_errs else None
                pitch_mae = float(np.mean(pitch_errs)) if pitch_errs else None

                synth_x, _ = musicalize_waveform(
                    sp_ex, sr, targets, t_ex, f0_ex, v_ex, backend=backend, apply_duration_warp=True, genre="pop"
                )
                m = evaluate_musicalization(sp_ex, synth_x, sr, targets)
                wer = compute_whisper_wer(sp_ex, synth_x, sr)

                if idx == 0:
                    wav_out = samples_dir / f"test_0_{arm}.wav"
                    sf.write(wav_out, synth_x, sr, subtype="PCM_24")
                    if arm == winning_arch:
                        best_wav = samples_dir / "test_0_bpdr_sts.wav"
                        sf.write(best_wav, synth_x, sr, subtype="PCM_24")
                        render_vocal_with_chords(best_wav, samples_dir / "test_0_combined.wav", bpm=pop_prof.bpm, genre="pop")
                        # Render Genre Showcase samples (Pop, Lo-fi, Gospel)
                        for g_name in decl.get("genre_demo_profiles", ["pop", "lofi", "gospel"]):
                            gp = get_genre_profile(g_name)
                            g_targets = predictions_to_target_spans(
                                spans,
                                pros["speaker_median_hz"],
                                pd[0].numpy(),
                                pp[0].numpy(),
                                scale=gp.scale,
                                register_lift_st=gp.register_lift_st,
                                max_dur_scale=gp.max_dur_scale,
                                ablation_mode="full",
                            )
                            gx, _ = musicalize_waveform(
                                sp_ex, sr, g_targets, t_ex, f0_ex, v_ex, backend="parselmouth", apply_duration_warp=True, genre=gp.name
                            )
                            sf.write(samples_dir / f"test_0_genre_{gp.name}.wav", gx, sr, subtype="PCM_24")

            t_s, f0_s, v_s, _ = extract_f0_independent(synth_x, sr)
            gate_s = classify_vocal_input(synth_x, sr, t_s, f0_s, v_s)
            ds = evaluate_downstream_harmony(synth_x, sr, bpm=pop_prof.bpm, genre="pop")
            elapsed_s = round(time.perf_counter() - t_start, 4)

            arm_rows[arm].append({
                "singer_id": rec["singer_id"],
                "song_id": rec["song_id"],
                "duration_ratio_mae": round(dur_mae, 4) if dur_mae is not None else None,
                "pitch_rel_mae_semitones": round(pitch_mae, 4) if pitch_mae is not None else None,
                "plateau_fraction_after": m["plateau_fraction_after"],
                "intra_syllable_f0_std_cents_after": m["intra_syllable_f0_std_cents_after"],
                "scale_adherence_after": m["scale_adherence_after"],
                "prosodic_contour_spearman": m["prosodic_contour_spearman"],
                "mfcc_cosine_similarity": m["mfcc_cosine_similarity"],
                "melodic_interval_std_semitones_after": m["melodic_interval_std_semitones_after"],
                "melodic_range_semitones_after": m["melodic_range_semitones_after"],
                "register_shift_semitones": m["register_shift_semitones"],
                "duration_ratio_actual": m["duration_ratio_actual"],
                "voiced_preservation_ratio": m["voiced_preservation_ratio"],
                "whisper_wer": wer,
                "harmonizability_score_after": gate_s.harmonizability_score,
                "downstream_chord_tone_ratio": ds.get("chord_tone_ratio"),
                "downstream_mean_note_duration_s": ds.get("mean_note_duration_s"),
                "downstream_n_notes": ds.get("n_notes"),
                "latency_s": elapsed_s,
            })

    metric_keys = [
        "duration_ratio_mae",
        "pitch_rel_mae_semitones",
        "plateau_fraction_after",
        "intra_syllable_f0_std_cents_after",
        "scale_adherence_after",
        "prosodic_contour_spearman",
        "mfcc_cosine_similarity",
        "melodic_interval_std_semitones_after",
        "melodic_range_semitones_after",
        "register_shift_semitones",
        "duration_ratio_actual",
        "voiced_preservation_ratio",
        "whisper_wer",
        "harmonizability_score_after",
        "downstream_chord_tone_ratio",
        "downstream_mean_note_duration_s",
        "latency_s",
    ]
    summary = {
        arm: {k: _bootstrap_ci([r[k] for r in rows], decl["bootstrap_resamples"], decl["seed"]) for k in metric_keys}
        for arm, rows in arm_rows.items()
    }

    # Paired Wilcoxon significance tests
    wilcoxon_metrics = [
        "plateau_fraction_after",
        "scale_adherence_after",
        "prosodic_contour_spearman",
        "mfcc_cosine_similarity",
        "whisper_wer",
        "harmonizability_score_after",
        "downstream_chord_tone_ratio",
        "downstream_mean_note_duration_s",
        "pitch_rel_mae_semitones",
    ]
    paired_wilcoxon: Dict[str, Dict[str, Any]] = {}
    for a_name, b_name in decl.get("paired_comparisons", []):
        arm_a = winning_arch if a_name == "bpdr_best" else a_name
        arm_b = winning_arch if b_name == "bpdr_best" else b_name
        if arm_a not in arm_rows or arm_b not in arm_rows:
            continue
        pair_key = f"{a_name}_vs_{b_name}"
        paired_wilcoxon[pair_key] = {}
        for mk in wilcoxon_metrics:
            va = [r[mk] for r in arm_rows[arm_a]]
            vb = [r[mk] for r in arm_rows[arm_b]]
            stat = paired_significance_test(va, vb, n_boot=decl["bootstrap_resamples"], seed=decl["seed"])
            if stat["n"] > 0:
                paired_wilcoxon[pair_key][mk] = stat

    # Mode 2 Controlled Drift Benchmark & Cross-Domain Eval
    voc_dir = WORKSPACE / "datasets" / "vocadito" / "Audio"
    voc_tracks = sorted(voc_dir.glob("*.wav"), key=lambda p: p.name)
    print(f"[Phase 4 v2.1] Running Mode 2 Drift Benchmark on 10 Vocadito tracks...")
    drift_bench = _run_mode2_drift_benchmark(voc_tracks, samples_dir, n_tracks=10)
    print(
        f"  Mode 2 Drift: before={drift_bench['mean_abs_drift_before_cents']}c -> "
        f"after={drift_bench['mean_abs_drift_after_cents']}c (pass<25c: {drift_bench['passes_25c_target']})"
    )

    print(f"[Phase 4 v2.1] Running Zero-Shot Cross-Domain Eval (Studio, HumTrans, Vocadito 40)...")
    cross_domain = _run_cross_domain_eval(voc_tracks, ckpts[winning_arch], winning_arch)

    print(f"[Phase 4 v2.1] Generating 3 publication figures (300 DPI PNG + PDF)...")
    created_figs = _generate_figures(fig_dir, samples_dir, p2c_data, summary, paired_wilcoxon, drift_bench, winning_arch)

    report = {
        "experiment_id": decl["experiment_id"],
        "declaration_sha256": decl_sha,
        "winning_arch": winning_arch,
        "checkpoint_sha256": {k: sha256_file(v) for k, v in ckpts.items()},
        "n_test_utterances": len(test_recs),
        "test_singers": test_singers,
        "summary_with_95ci": summary,
        "paired_wilcoxon": paired_wilcoxon,
        "mode2_drift_benchmark": drift_bench,
        "cross_domain_eval": cross_domain,
        "figures_created": created_figs,
        "per_utterance": arm_rows,
    }
    res_path = out_dir / "phase4_v2_1_results.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Phase 4 v2.1] Complete! Saved: {res_path}")
    for arm in arms:
        s = summary[arm]
        print(
            f"  [{arm:14s}] plat={s['plateau_fraction_after']['mean']} "
            f"scale={s['scale_adherence_after']['mean']} spearman={s['prosodic_contour_spearman']['mean']} "
            f"mfcc={s['mfcc_cosine_similarity']['mean']} wer={s['whisper_wer']['mean']} "
            f"chord={s['downstream_chord_tone_ratio']['mean']} harm={s['harmonizability_score_after']['mean']}"
        )


if __name__ == "__main__":
    main()
