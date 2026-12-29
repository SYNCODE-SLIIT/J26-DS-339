"""Phase 4 single pre-registered confirmatory test run on the 12 sealed NUS-48E test utterances."""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))
sys.path.insert(0, str(BPDR_STS_ROOT / "tools"))

from bpdr_sts import (
    compute_plateau_fraction,
    evaluate_musicalization,
    extract_disentangled_prosody,
    extract_f0_independent,
    musicalize_waveform,
    plan_heuristic_musical_targets,
    sha256_file,
)
from bpdr_sts.dataset import extract_paired_alignment_example
from bpdr_sts.downstream import evaluate_downstream_harmony
from bpdr_sts.models import BPDRSTSModel, EntangledSTSModel, predictions_to_target_spans, spans_to_feature_tensors
from serve_review import render_vocal_with_chords


def _load_mono(path: Path, max_s: Optional[float] = None) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = np.asarray(x, dtype=np.float32)
    if max_s is not None and len(x) > int(round(max_s * sr)):
        x = x[: int(round(max_s * sr))]
    return x, int(sr)


def _bootstrap_ci(vals: List[float], n_boot: int = 1000, seed: int = 339) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None}
    arr = np.array(clean, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    n = len(arr)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = float(np.mean(arr[idx]))
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
    }


def _resolve_path(p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    if path.exists() or path.parent.exists():
        return path.resolve()
    return (BPDR_STS_ROOT / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 confirmatory test on sealed NUS-48E test split.")
    parser.add_argument("--out-dir", default=str(BPDR_STS_ROOT / "results" / "phase4"), help="Output directory")
    parser.add_argument("--bpdr-ckpt", default=None, help="Optional override path for BPDR-STS checkpoint")
    parser.add_argument("--entangled-ckpt", default=None, help="Optional override path for Entangled checkpoint")
    args = parser.parse_args()

    decl_path = BPDR_STS_ROOT / "declarations" / "phase4_confirmatory_test_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    manifest_path = BPDR_STS_ROOT / "results" / "phase1" / "paired_corpora_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_recs = [r for r in manifest["records"] if r["split"] == "test"]
    test_singers = sorted({r["singer_id"] for r in test_recs})
    assert len(test_recs) == decl["expected_test_n"], f"Expected {decl['expected_test_n']}, got {len(test_recs)}"
    assert test_singers == sorted(decl["expected_test_singers"]), f"Unexpected singers: {test_singers}"

    ent_ckpt = _resolve_path(args.entangled_ckpt) if args.entangled_ckpt else (BPDR_STS_ROOT / decl["frozen_checkpoints"]["entangled"])
    bpdr_ckpt = _resolve_path(args.bpdr_ckpt) if args.bpdr_ckpt else (BPDR_STS_ROOT / decl["frozen_checkpoints"]["bpdr_sts"])

    ent_model = EntangledSTSModel()
    ent_model.load_state_dict(torch.load(ent_ckpt, map_location="cpu", weights_only=True))
    ent_model.eval()

    bpdr_model = BPDRSTSModel()
    bpdr_model.load_state_dict(torch.load(bpdr_ckpt, map_location="cpu", weights_only=True))
    bpdr_model.eval()

    out_dir = _resolve_path(args.out_dir)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    excerpt_s = float(decl["excerpt_max_s"])

    arm_rows: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in decl["arms"]}

    for idx, rec in enumerate(test_recs):
        sp_full, sr = _load_mono(Path(rec["speech_wav"]), max_s=None)
        sg_full, _ = _load_mono(Path(rec["sing_wav"]), max_s=None)
        sp_ex, _ = _load_mono(Path(rec["speech_wav"]), max_s=excerpt_s)

        t_ex, f0_ex, v_ex, _ = extract_f0_independent(sp_ex, sr)
        pros = extract_disentangled_prosody(sp_ex, sr, t_ex, f0_ex, v_ex)
        spans = pros["spans"]

        # Ground-truth paired alignment on full song for duration/pitch MAE reference
        aligned = extract_paired_alignment_example(sp_ex, sg_full[: int(round(excerpt_s * 1.6 * sr))], sr)
        pair_map = {p["speech_span_id"]: p for p in aligned["alignment_pairs"]}

        if idx == 0:
            sf.write(samples_dir / "test_0_raw_speech.wav", sp_ex, sr, subtype="PCM_24")

        for arm in decl["arms"]:
            t_start = time.perf_counter()
            if arm == "raw_speech":
                synth_x = sp_ex
                plat_raw = compute_plateau_fraction(t_ex, f0_ex, v_ex)
                # Baseline metrics against self
                heur_t = plan_heuristic_musical_targets(spans, pros["speaker_median_hz"])
                m = evaluate_musicalization(sp_ex, sp_ex, sr, heur_t)
                dur_mae, pitch_mae = None, None
            else:
                if arm == "heuristic":
                    targets = plan_heuristic_musical_targets(spans, pros["speaker_median_hz"])
                else:
                    mdl = ent_model if arm == "entangled" else bpdr_model
                    xb, xp = spans_to_feature_tensors(spans, total_duration_s=len(sp_ex) / sr)
                    with torch.no_grad():
                        pd, pp, _ = mdl(torch.from_numpy(xb).unsqueeze(0), torch.from_numpy(xp).unsqueeze(0))
                    targets = predictions_to_target_spans(
                        spans, pros["speaker_median_hz"], pd[0].numpy(), pp[0].numpy(), ablation_mode="full"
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

                synth_x, _ = musicalize_waveform(sp_ex, sr, targets, t_ex, f0_ex, v_ex, backend="parselmouth")
                if idx == 0:
                    wav_out = samples_dir / f"test_0_{arm}.wav"
                    sf.write(wav_out, synth_x, sr, subtype="PCM_24")
                    if arm == "bpdr_sts":
                        render_vocal_with_chords(wav_out, samples_dir / "test_0_combined.wav", bpm=100.0, genre="pop")
                m = evaluate_musicalization(sp_ex, synth_x, sr, targets)

            ds = evaluate_downstream_harmony(synth_x, sr, bpm=100.0, genre="pop")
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
                "downstream_chord_tone_ratio": ds.get("chord_tone_ratio"),
                "downstream_mean_note_duration_s": ds.get("mean_note_duration_s"),
                "downstream_n_notes": ds.get("n_notes"),
                "latency_s": elapsed_s,
            })

    summary = {}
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
        "downstream_chord_tone_ratio",
        "downstream_mean_note_duration_s",
        "latency_s",
    ]
    for arm, rows in arm_rows.items():
        summary[arm] = {k: _bootstrap_ci([r[k] for r in rows], decl["bootstrap_resamples"], decl["seed"]) for k in metric_keys}

    report = {
        "experiment_id": decl["experiment_id"],
        "declaration_sha256": decl_sha,
        "checkpoint_sha256": {
            "entangled": sha256_file(ent_ckpt),
            "bpdr_sts": sha256_file(bpdr_ckpt),
        },
        "n_test_utterances": len(test_recs),
        "test_singers": test_singers,
        "summary_with_95ci": summary,
        "per_utterance": arm_rows,
    }
    res_path = out_dir / "phase4_confirmatory_results.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 4 confirmatory results written to: {res_path}")
    for arm in decl["arms"]:
        s = summary[arm]
        print(
            f"  [{arm}] plat={s['plateau_fraction_after']['mean']}, std_c={s['intra_syllable_f0_std_cents_after']['mean']}, "
            f"scale={s['scale_adherence_after']['mean']}, spearman={s['prosodic_contour_spearman']['mean']}, "
            f"mfcc={s['mfcc_cosine_similarity']['mean']}, int_std={s['melodic_interval_std_semitones_after']['mean']}, "
            f"reg_shift={s['register_shift_semitones']['mean']}, dur_x={s['duration_ratio_actual']['mean']}, "
            f"chord_tone={s['downstream_chord_tone_ratio']['mean']}"
        )


if __name__ == "__main__":
    main()
