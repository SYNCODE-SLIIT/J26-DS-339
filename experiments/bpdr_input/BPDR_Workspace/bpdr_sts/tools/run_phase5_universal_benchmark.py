"""Phase 5 BPDR-STS v3 Universal Robustness, Naturalness vs v2.1, Any-Background & Tessitura Benchmark."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))
sys.path.insert(0, str(BPDR_STS_ROOT / "tools"))

from bpdr_sts import (  # noqa: E402
    classify_vocal_input,
    evaluate_musicalization,
    extract_disentangled_prosody,
    extract_f0_independent,
    musicalize_waveform,
    sha256_file,
)
from bpdr_sts.downstream import evaluate_downstream_harmony  # noqa: E402
from bpdr_sts.genre_profiles import get_genre_profile  # noqa: E402
from bpdr_sts.metrics import compute_whisper_wer, paired_significance_test  # noqa: E402
from bpdr_sts.models import build_model, predictions_to_target_spans, spans_to_feature_tensors  # noqa: E402
from bpdr_sts.pipeline import V2_1_CHECKPOINT, process_vocal_file  # noqa: E402
from bpdr_sts.preprocess import classify_vocal_tessitura, preprocess_universal_vocal  # noqa: E402
from serve_review import _synthesize_warm_chord_pad, render_vocal_with_chords  # noqa: E402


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


def _load_v2_1_model(ckpt_path: Path, arch: str = "bpdr_bigru") -> torch.nn.Module:
    mdl = build_model(arch)
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    mdl.load_state_dict(sd)
    mdl.eval()
    return mdl


def _make_backing_music_bleed(vocal: np.ndarray, sr: int, snr_db: float) -> np.ndarray:
    """Mix vocal with realistic broadband backing music (chords + bright synth + percussion) at target SNR (dB)."""
    dur_s = len(vocal) / float(sr)
    chord_seq = ["C:maj", "G:maj", "A:min", "F:maj"]
    bar_s = 2.0
    chords = []
    t_cur = 0.0
    idx = 0
    while t_cur < dur_s:
        chords.append({"start_s": t_cur, "end_s": min(dur_s, t_cur + bar_s), "label": chord_seq[idx % len(chord_seq)]})
        t_cur += bar_s
        idx += 1

    pad = _synthesize_warm_chord_pad(chords, len(vocal), sr).astype(np.float64)
    # Add rich polyphonic bright synth chords + hi-hat/snare groove so backing track has realistic broadband energy
    t = np.arange(len(vocal), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(339)
    synth = np.zeros(len(vocal), dtype=np.float64)
    chord_freqs = [
        (261.63, 329.63, 392.00, 523.25, 659.25),
        (196.00, 246.94, 293.66, 392.00, 587.33),
        (220.00, 261.63, 329.63, 440.00, 659.25),
        (174.61, 220.00, 261.63, 349.23, 523.25),
    ]
    bar_n = max(1, int(round(bar_s * sr)))
    for b_i, s0 in enumerate(range(0, len(vocal), bar_n)):
        s1 = min(len(vocal), s0 + bar_n)
        tl = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        for f in chord_freqs[b_i % len(chord_freqs)]:
            for h in (1, 2, 3, 4, 5):
                if f * h < 0.45 * sr:
                    synth[s0:s1] += (0.22 / h) * np.sin(2.0 * np.pi * f * h * tl)
    # Add subtle 8th-note hi-hat + kick/snare pulse
    perc = np.zeros(len(vocal), dtype=np.float64)
    eighth_n = max(1, int(round(0.25 * sr)))
    for p_i, s0 in enumerate(range(0, len(vocal), eighth_n)):
        s1 = min(len(vocal), s0 + int(round(0.06 * sr)))
        tl = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        burst = rng.standard_normal(s1 - s0) * np.exp(-tl / 0.018)
        perc[s0:s1] += 0.35 * burst
        if p_i % 4 == 2:
            perc[s0:s1] += 0.45 * rng.standard_normal(s1 - s0) * np.exp(-tl / 0.035)

    backing = 0.5 * pad + 0.7 * synth + 0.5 * perc
    v_rms = float(np.sqrt(np.mean(vocal.astype(np.float64) ** 2) + 1e-12))
    b_rms = float(np.sqrt(np.mean(backing ** 2) + 1e-12))
    if b_rms > 1e-9:
        target_b_rms = v_rms * (10.0 ** (-snr_db / 20.0))
        backing = backing * (target_b_rms / b_rms)

    mix = vocal.astype(np.float64) + backing
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 0.94:
        mix = mix * (0.94 / peak)
    return mix.astype(np.float32)


def run_benchmark_1_sealed_nus48e(
    decl: Dict[str, Any],
    samples_dir: Path,
) -> Dict[str, Any]:
    """Benchmark 1: BPDR-STS v3 Natural Voice vs v2.1 on Sealed NUS-48E (n=12)."""
    v2_1_json = BPDR_STS_ROOT / decl["v2_1_baseline_results"]
    v2_1_data = json.loads(v2_1_json.read_text(encoding="utf-8"))
    winning_arch = str(v2_1_data.get("winning_arch", "bpdr_bigru"))
    v2_1_rows = v2_1_data["per_utterance"][winning_arch]

    ckpt_path = BPDR_STS_ROOT / decl["checkpoint"]
    if not ckpt_path.is_file():
        ckpt_path = V2_1_CHECKPOINT
    mdl = _load_v2_1_model(ckpt_path, arch=winning_arch)

    manifest_path = BPDR_STS_ROOT / "results" / "phase1" / "paired_corpora_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_recs = [r for r in manifest["records"] if r["split"] == "test"]
    test_singers = sorted({r["singer_id"] for r in test_recs})
    assert len(test_recs) == decl["expected_test_n"]
    assert test_singers == sorted(decl["expected_test_singers"])

    excerpt_s = float(decl["excerpt_max_s"])
    pop_prof = get_genre_profile("pop")
    v3_rows: List[Dict[str, Any]] = []

    print(f"[Benchmark 1] Running BPDR-STS v3 Natural Synthesis on Sealed NUS-48E (n={len(test_recs)})...")
    for idx, rec in enumerate(test_recs):
        t_start = time.perf_counter()
        sp_ex, sr = _load_mono(Path(rec["speech_wav"]), max_s=excerpt_s)
        t_ex, f0_ex, v_ex, _ = extract_f0_independent(sp_ex, sr)
        pros = extract_disentangled_prosody(sp_ex, sr, t_ex, f0_ex, v_ex)
        spans = pros["spans"]
        med_hz = float(pros["speaker_median_hz"])
        tess = classify_vocal_tessitura(med_hz)
        eff_lift = float(pop_prof.register_lift_st) * float(tess["lift_scale"])
        max_up_st = float(tess["max_up_st"])

        xb, xp = spans_to_feature_tensors(spans, total_duration_s=len(sp_ex) / sr)
        with torch.no_grad():
            pd, pp, _ = mdl(torch.from_numpy(xb).unsqueeze(0), torch.from_numpy(xp).unsqueeze(0))

        targets = predictions_to_target_spans(
            spans,
            med_hz,
            pd[0].numpy(),
            pp[0].numpy(),
            scale=pop_prof.scale,
            register_lift_st=eff_lift,
            max_dur_scale=pop_prof.max_dur_scale,
            ablation_mode="full",
        )
        synth_x, _ = musicalize_waveform(
            sp_ex,
            sr,
            targets,
            t_ex,
            f0_ex,
            v_ex,
            backend="parselmouth",
            apply_duration_warp=True,
            genre="pop",
            max_up_st=max_up_st,
        )
        m = evaluate_musicalization(sp_ex, synth_x, sr, targets)
        wer = compute_whisper_wer(sp_ex, synth_x, sr)
        t_s, f0_s, v_s, _ = extract_f0_independent(synth_x, sr)
        gate_s = classify_vocal_input(synth_x, sr, t_s, f0_s, v_s)
        ds = evaluate_downstream_harmony(synth_x, sr, bpm=pop_prof.bpm, genre="pop")
        elapsed_s = round(time.perf_counter() - t_start, 4)

        if idx == 0:
            nat_wav = samples_dir / "test_0_v3_natural.wav"
            comb_wav = samples_dir / "test_0_v3_combined.wav"
            sf.write(nat_wav, synth_x, sr, subtype="PCM_24")
            render_vocal_with_chords(nat_wav, comb_wav, bpm=pop_prof.bpm, genre="pop")

        v3_rows.append({
            "singer_id": rec["singer_id"],
            "song_id": rec["song_id"],
            "speaker_median_hz": round(med_hz, 2),
            "tessitura": tess["tessitura"],
            "effective_register_lift_st": round(eff_lift, 3),
            "max_up_st": max_up_st,
            "plateau_fraction_after": m["plateau_fraction_after"],
            "intra_syllable_f0_std_cents_after": m["intra_syllable_f0_std_cents_after"],
            "scale_adherence_after": m["scale_adherence_after"],
            "prosodic_contour_spearman": m["prosodic_contour_spearman"],
            "mfcc_cosine_similarity": m["mfcc_cosine_similarity"],
            "melodic_interval_std_semitones_after": m["melodic_interval_std_semitones_after"],
            "register_shift_semitones": m["register_shift_semitones"],
            "duration_ratio_actual": m["duration_ratio_actual"],
            "voiced_preservation_ratio": m["voiced_preservation_ratio"],
            "whisper_wer": wer,
            "harmonizability_score_after": gate_s.harmonizability_score,
            "downstream_chord_tone_ratio": ds.get("chord_tone_ratio"),
            "downstream_mean_note_duration_s": ds.get("mean_note_duration_s"),
            "latency_s": elapsed_s,
        })
        print(
            f"  [{idx+1:2d}/12] {rec['singer_id']}/{rec['song_id']} ({tess['tessitura']:4s} {med_hz:5.1f}Hz) "
            f"WER={wer} MFCC={m['mfcc_cosine_similarity']} plat={m['plateau_fraction_after']} "
            f"scale={m['scale_adherence_after']} chord={ds.get('chord_tone_ratio')}"
        )

    metric_keys = decl["benchmark_1_naturalness"]["metrics"]
    n_boot = int(decl["bootstrap_resamples"])
    seed = int(decl["seed"])

    v3_summary = {k: _bootstrap_ci([r.get(k) for r in v3_rows], n_boot, seed) for k in metric_keys}
    v2_1_summary = {k: _bootstrap_ci([r.get(k) for r in v2_1_rows], n_boot, seed) for k in metric_keys}

    paired_wilcoxon: Dict[str, Any] = {}
    for mk in (
        "whisper_wer",
        "mfcc_cosine_similarity",
        "plateau_fraction_after",
        "intra_syllable_f0_std_cents_after",
        "scale_adherence_after",
        "prosodic_contour_spearman",
        "register_shift_semitones",
        "duration_ratio_actual",
        "harmonizability_score_after",
        "downstream_chord_tone_ratio",
        "downstream_mean_note_duration_s",
    ):
        va = [r.get(mk) for r in v3_rows]
        vb = [r.get(mk) for r in v2_1_rows]
        stat = paired_significance_test(va, vb, n_boot=n_boot, seed=seed)
        if stat["n"] > 0:
            paired_wilcoxon[mk] = stat

    v3_wer = v3_summary["whisper_wer"]["mean"]
    v2_wer = v2_1_summary["whisper_wer"]["mean"]
    return {
        "n_test_utterances": len(v3_rows),
        "test_singers": test_singers,
        "winning_arch": winning_arch,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "v3_natural_summary": v3_summary,
        "v2_1_baseline_summary": v2_1_summary,
        "paired_wilcoxon_v3_vs_v2_1": paired_wilcoxon,
        "wer_improved_vs_v2_1": bool(v3_wer is not None and v2_wer is not None and v3_wer < v2_wer),
        "per_utterance_v3": v3_rows,
    }


def run_benchmark_2_any_background(
    decl: Dict[str, Any],
    samples_dir: Path,
) -> Dict[str, Any]:
    """Benchmark 2: Any-Background Stress Test (4 real noisy clips + 2 synthetic vocal+music bleed)."""
    print("\n[Benchmark 2] Running Any-Background Stress Test (Real Noisy + Synthetic Music Bleed)...")
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)

        # Part A: 4 real noisy clips
        for rel in decl["benchmark_2_any_background"]["real_noisy_clips"]:
            p = WORKSPACE / rel
            if not p.is_file():
                print(f"  [SKIP] missing {p}")
                continue
            out_sub = tmp_root / p.stem
            res = process_vocal_file(p, out_sub, max_s=15.0)
            prep = res.get("preprocess_report", {})
            if p.name == "hum_rain_0db.wav" and res.get("accepted_audio"):
                sf.write(
                    samples_dir / "noisy_rain_rescued.wav",
                    *_load_mono(Path(res["accepted_audio"])),
                    subtype="PCM_24",
                )
            row = {
                "clip": p.name,
                "category": "real_noisy",
                "status": res["status"],
                "applied_hdemucs": bool(prep.get("applied_hdemucs", False)),
                "applied_denoise": bool(prep.get("applied_denoise", False)),
                "applied_level_norm": bool(prep.get("applied_level_norm", False)),
                "bleed_before": prep.get("bleed_before"),
                "bleed_after": prep.get("bleed_after"),
                "snr_before_db": prep.get("snr_before_db"),
                "snr_after_db": prep.get("snr_after_db"),
                "noise_floor_before_db": prep.get("noise_floor_before_db"),
                "noise_floor_after_db": prep.get("noise_floor_after_db"),
                "harmonizability_before": res["harmonizability_score_before"],
                "harmonizability_after": res["harmonizability_score_after"],
                "latency_s": res["latency_s"],
            }
            rows.append(row)
            print(
                f"  [real] {p.name:20s} status={res['status']:20s} "
                f"hdemucs={row['applied_hdemucs']} denoise={row['applied_denoise']} "
                f"snr={row['snr_before_db']}->{row['snr_after_db']} dB "
                f"bleed={row['bleed_before']}->{row['bleed_after']} lat={row['latency_s']}s"
            )

        # Part B: 2 synthetic vocal+music bleed mixtures
        for spec in decl["benchmark_2_any_background"]["synthetic_music_bleed_mixtures"]:
            src_p = WORKSPACE / spec["vocal_source"]
            if not src_p.is_file():
                print(f"  [SKIP] missing {src_p}")
                continue
            v_clean, sr = _load_mono(src_p, max_s=10.0)
            mix = _make_backing_music_bleed(v_clean, sr, float(spec["snr_db"]))
            mix_wav = tmp_root / f"{spec['name']}.wav"
            sf.write(mix_wav, mix, sr, subtype="PCM_24")

            if spec["save_as"] == "music_bleed_isolated.wav":
                sf.write(samples_dir / "music_bleed_raw.wav", mix, sr, subtype="PCM_24")

            res = process_vocal_file(mix_wav, tmp_root / f"out_{spec['name']}", max_s=10.0)
            prep = res.get("preprocess_report", {})
            if res.get("accepted_audio"):
                sf.write(
                    samples_dir / spec["save_as"],
                    *_load_mono(Path(res["accepted_audio"])),
                    subtype="PCM_24",
                )
            else:
                # Also save preprocessed isolated vocal directly if gate rejected
                x_iso, _ = preprocess_universal_vocal(mix, sr)
                sf.write(samples_dir / spec["save_as"], x_iso, sr, subtype="PCM_24")

            row = {
                "clip": spec["name"],
                "category": "synthetic_music_bleed",
                "snr_db": float(spec["snr_db"]),
                "status": res["status"],
                "applied_hdemucs": bool(prep.get("applied_hdemucs", False)),
                "applied_denoise": bool(prep.get("applied_denoise", False)),
                "applied_level_norm": bool(prep.get("applied_level_norm", False)),
                "bleed_before": prep.get("bleed_before"),
                "bleed_after": prep.get("bleed_after"),
                "snr_before_db": prep.get("snr_before_db"),
                "snr_after_db": prep.get("snr_after_db"),
                "harmonizability_before": res["harmonizability_score_before"],
                "harmonizability_after": res["harmonizability_score_after"],
                "latency_s": res["latency_s"],
                "saved_sample": spec["save_as"],
            }
            rows.append(row)
            print(
                f"  [bleed] {spec['name']:28s} status={res['status']:20s} "
                f"hdemucs={row['applied_hdemucs']} denoise={row['applied_denoise']} "
                f"bleed={row['bleed_before']}->{row['bleed_after']} "
                f"snr={row['snr_before_db']}->{row['snr_after_db']} dB lat={row['latency_s']}s"
            )

    n_denoised = sum(1 for r in rows if r["applied_denoise"])
    n_hdemucs = sum(1 for r in rows if r["applied_hdemucs"])
    return {
        "n_clips": len(rows),
        "n_applied_denoise": n_denoised,
        "n_applied_hdemucs": n_hdemucs,
        "clips": rows,
    }


def run_benchmark_3_tessitura() -> Dict[str, Any]:
    """Benchmark 3: Any-Voice Tessitura Coverage across NUS-48E Sealed Test & Vocadito."""
    print("\n[Benchmark 3] Running Any-Voice Tessitura Check across NUS-48E & Vocadito...")
    entries: List[Dict[str, Any]] = []

    manifest_path = BPDR_STS_ROOT / "results" / "phase1" / "paired_corpora_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rec in [r for r in manifest["records"] if r["split"] == "test"]:
        x, sr = _load_mono(Path(rec["speech_wav"]), max_s=15.0)
        t, f0, v, _ = extract_f0_independent(x, sr)
        vf0 = f0[v & (f0 > 0)]
        med_hz = float(np.median(vf0)) if len(vf0) else 0.0
        tess = classify_vocal_tessitura(med_hz)
        entries.append({
            "corpus": "nus48e_sealed_test",
            "id": f"{rec['singer_id']}_{rec['song_id']}",
            **tess,
        })

    voc_dir = WORKSPACE / "datasets" / "vocadito" / "Audio"
    for vw in sorted(voc_dir.glob("*.wav"), key=lambda p: p.name):
        x, sr = _load_mono(vw, max_s=15.0)
        t, f0, v, _ = extract_f0_independent(x, sr)
        vf0 = f0[v & (f0 > 0)]
        med_hz = float(np.median(vf0)) if len(vf0) else 0.0
        tess = classify_vocal_tessitura(med_hz)
        entries.append({
            "corpus": "vocadito",
            "id": vw.name,
            **tess,
        })

    buckets: Dict[str, Dict[str, Any]] = {}
    for b in ("low", "mid", "high"):
        sub = [e for e in entries if e["tessitura"] == b]
        hz_vals = [float(e["speaker_median_hz"]) for e in sub if e["speaker_median_hz"] > 0]
        buckets[b] = {
            "count": len(sub),
            "nus48e_count": sum(1 for e in sub if e["corpus"] == "nus48e_sealed_test"),
            "vocadito_count": sum(1 for e in sub if e["corpus"] == "vocadito"),
            "min_hz": round(min(hz_vals), 1) if hz_vals else None,
            "max_hz": round(max(hz_vals), 1) if hz_vals else None,
            "lift_scale": sub[0]["lift_scale"] if sub else None,
            "max_up_st": sub[0]["max_up_st"] if sub else None,
            "examples": [e["id"] for e in sub[:4]],
        }
        print(
            f"  [{b:4s}] n={buckets[b]['count']:2d} (NUS-48E={buckets[b]['nus48e_count']}, Vocadito={buckets[b]['vocadito_count']}) "
            f"range={buckets[b]['min_hz']}-{buckets[b]['max_hz']} Hz "
            f"lift_scale={buckets[b]['lift_scale']} max_up_st={buckets[b]['max_up_st']}"
        )

    return {
        "n_total_voices": len(entries),
        "all_three_buckets_covered": all(buckets[b]["count"] > 0 for b in ("low", "mid", "high")),
        "buckets": buckets,
        "entries": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 BPDR-STS v3 Universal Robustness Benchmark.")
    parser.add_argument("--out-dir", default=str(BPDR_STS_ROOT / "results" / "phase5_v3"))
    parser.add_argument("--only-benchmark2", action="store_true", help="Re-run only Benchmark 2 and merge into existing JSON.")
    args = parser.parse_args()

    decl_path = BPDR_STS_ROOT / "declarations" / "phase5_universal_robustness_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "phase5_universal_results.json"

    if args.only_benchmark2 and res_path.is_file():
        report = json.loads(res_path.read_text(encoding="utf-8"))
        report["benchmark_2_any_background"] = run_benchmark_2_any_background(decl, samples_dir)
        res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[Phase 5 v3] Updated Benchmark 2 in: {res_path}")
        return

    b1 = run_benchmark_1_sealed_nus48e(decl, samples_dir)
    b2 = run_benchmark_2_any_background(decl, samples_dir)
    b3 = run_benchmark_3_tessitura()

    report = {
        "experiment_id": decl["experiment_id"],
        "version": decl["version"],
        "declaration_sha256": decl_sha,
        "benchmark_1_naturalness": b1,
        "benchmark_2_any_background": b2,
        "benchmark_3_tessitura": b3,
    }
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    s3 = b1["v3_natural_summary"]
    s2 = b1["v2_1_baseline_summary"]
    print(f"\n[Phase 5 v3] Saved: {res_path}")
    print(
        f"  v3 Natural vs v2.1: WER {s2['whisper_wer']['mean']} -> {s3['whisper_wer']['mean']} | "
        f"MFCC {s2['mfcc_cosine_similarity']['mean']} -> {s3['mfcc_cosine_similarity']['mean']} | "
        f"Plateau {s2['plateau_fraction_after']['mean']} -> {s3['plateau_fraction_after']['mean']} | "
        f"Scale {s2['scale_adherence_after']['mean']} -> {s3['scale_adherence_after']['mean']} | "
        f"Chord {s2['downstream_chord_tone_ratio']['mean']} -> {s3['downstream_chord_tone_ratio']['mean']}"
    )


if __name__ == "__main__":
    main()
