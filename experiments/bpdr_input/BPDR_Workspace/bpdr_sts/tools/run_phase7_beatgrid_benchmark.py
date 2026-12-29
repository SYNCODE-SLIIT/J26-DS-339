"""Phase 7: Pre-registered sealed NUS-48E ablation comparing Greedy vs Phrase HIVD vs Beat-Grid HIVD."""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
REPO_ROOT = WORKSPACE.parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts import (
    evaluate_musicalization,
    extract_disentangled_prosody,
    extract_f0_independent,
    musicalize_waveform,
    sha256_file,
)
from bpdr_sts.decomposition import analyze_phrase_structure
from bpdr_sts.downstream import _infer_major_tonic, _label_to_pcs, _tile_to_sixteen_bars, evaluate_downstream_harmony, extract_notes_from_audio
from bpdr_sts.genre_profiles import get_genre_profile
from bpdr_sts.hivd import decode_harmony_implicative, harmonic_implication_energy
from bpdr_sts.metrics import compute_whisper_wer, paired_significance_test
from bpdr_sts.models import build_model, predictions_to_target_spans, spans_to_feature_tensors
from bpdr_sts.preprocess import classify_vocal_tessitura


def _load_mono(path: Path, max_s: Optional[float] = 15.0) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = np.asarray(x, dtype=np.float32)
    if max_s is not None and len(x) > int(round(max_s * sr)):
        x = x[: int(round(max_s * sr))]
    return x, int(sr)


def _bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 339) -> Dict[str, Optional[float]]:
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


def _pasan_confidence(audio: np.ndarray, sr: int, bpm: float = 104.0) -> Tuple[Optional[float], Optional[float]]:
    notes = extract_notes_from_audio(audio, sr)
    if not notes:
        return None, None
    tonic_pc = _infer_major_tonic(notes)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from pp1_demo.adapters import pasan
        from pp1_demo.contracts import Settings, beat_grid

        tiled, total = _tile_to_sixteen_bars(notes, bpm)
        settings = Settings(tonic_pc=tonic_pc, bpm=bpm, genre="pop")
        beats = [dict(b, meter=4) for b in beat_grid(total, settings)]
        plan = pasan.predict(tiled, beats, settings)
        probs = [float(c["root_probability"]) for c in plan["chords"]]
        surp = [-float(np.log(max(p, 1e-6))) for p in probs]
        return round(float(np.mean(probs)), 4), round(float(np.mean(surp)), 4)
    except Exception:
        return None, None


def _render_vocal_with_chords(vocal: np.ndarray, sr: int, bpm: float = 104.0, genre: str = "pop") -> Optional[np.ndarray]:
    notes = extract_notes_from_audio(vocal, sr)
    if not notes:
        return None
    tonic_pc = _infer_major_tonic(notes)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from pp1_demo.adapters import pasan, rahul
        from pp1_demo.contracts import Settings, beat_grid

        tiled, total = _tile_to_sixteen_bars(notes, bpm)
        settings = Settings(tonic_pc=tonic_pc, bpm=bpm, genre=genre)
        beats = [dict(b, meter=4) for b in beat_grid(total, settings)]
        plan = pasan.predict(tiled, beats, settings)
        refined = rahul.predict(tiled, plan["chords"], settings)

        dur_s = len(vocal) / sr
        pad = np.zeros(len(vocal), dtype=np.float32)
        t_all = np.arange(len(vocal), dtype=np.float32) / sr
        for ch in refined["chords"]:
            if ch["start_s"] >= dur_s:
                break
            s0 = max(0, int(round(ch["start_s"] * sr)))
            s1 = min(len(vocal), int(round(ch["end_s"] * sr)))
            if s1 - s0 < 64:
                continue
            pcs = _label_to_pcs(ch["label"])[:4]
            if not pcs:
                continue
            seg_t = t_all[s0:s1] - ch["start_s"]
            env = np.minimum(1.0, seg_t / 0.03) * np.minimum(1.0, (ch["end_s"] - t_all[s0:s1]) / 0.05)
            chord_wave = np.zeros(s1 - s0, dtype=np.float32)
            for pc in pcs:
                hz = 440.0 * (2.0 ** (((48 + pc) - 69) / 12.0))
                chord_wave += 0.65 * np.sin(2.0 * np.pi * hz * seg_t) + 0.25 * np.sin(4.0 * np.pi * hz * seg_t)
            pad[s0:s1] += (chord_wave / max(len(pcs), 1)) * env

        mixed = 0.88 * vocal + 0.28 * pad
        pk = float(np.max(np.abs(mixed)))
        if pk > 0.95:
            mixed = mixed * (0.95 / pk)
        return mixed.astype(np.float32)
    except Exception:
        return None


def main() -> None:
    decl_path = BPDR_STS_ROOT / "declarations" / "phase7_beatgrid_hivd_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    ckpt_path = BPDR_STS_ROOT / decl["frozen_checkpoint"]
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_model(saved.get("arch", "bpdr_bigru"))
    model.load_state_dict(saved["state_dict"])
    model.eval()

    manifest = json.loads((BPDR_STS_ROOT / "results" / "phase1" / "paired_corpora_manifest.json").read_text(encoding="utf-8"))
    test_recs = [r for r in manifest["records"] if r["split"] == "test"]
    assert len(test_recs) == decl["sealed_test_n"]
    assert sorted({r["singer_id"] for r in test_recs}) == sorted(decl["sealed_test_singers"])

    out_dir = BPDR_STS_ROOT / "results" / "phase7_beatgrid"
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    profile = get_genre_profile("pop")
    excerpt_s = float(decl["excerpt_max_s"])
    arm_rows: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in decl["arms"]}

    for idx, rec in enumerate(test_recs):
        sp_ex, sr = _load_mono(Path(rec["speech_wav"]), max_s=excerpt_s)
        t_ex, f0_ex, v_ex, _ = extract_f0_independent(sp_ex, sr)
        pros = extract_disentangled_prosody(sp_ex, sr, t_ex, f0_ex, v_ex)
        spans = pros["spans"]
        tess = classify_vocal_tessitura(pros["speaker_median_hz"])

        xb, xp = spans_to_feature_tensors(spans, total_duration_s=len(sp_ex) / sr)
        with torch.no_grad():
            pd, pp, deg_logits, _ = model.forward_with_logits(
                torch.from_numpy(xb).unsqueeze(0),
                torch.from_numpy(xp).unsqueeze(0),
            )
        pred_log_dur = pd[0].numpy()
        pred_semi_reg = pp[0].numpy()
        logits_np = deg_logits[0].numpy()
        p_info = analyze_phrase_structure(spans)
        sp_rel = np.array([s.rel_semitones for s in spans], dtype=float)
        durs = [s.duration_s for s in spans]
        onsets = [s.onset_s for s in spans]
        est_warped_durs = [
            float(s.duration_s) * float(np.clip(np.exp(float(pred_log_dur[j])), 0.75, profile.max_dur_scale))
            for j, s in enumerate(spans)
        ]

        for arm in decl["arms"]:
            t0 = time.perf_counter()
            if arm == "bpdr_sts_greedy":
                dec_semi, diag = decode_harmony_implicative(
                    logits_np, pred_semi_reg, sp_rel, durs, p_info["prominence"], p_info["is_phrase_end"],
                    genre="pop", lambda_harm=0.0,
                )
                preserve_deg = False
            elif arm == "bpdr_sts_hivd_phrase":
                dec_semi, diag = decode_harmony_implicative(
                    logits_np, pred_semi_reg, sp_rel, durs, p_info["prominence"], p_info["is_phrase_end"],
                    genre="pop", harmonic_focus="balanced",
                )
                preserve_deg = False
            else:
                dec_semi, diag = decode_harmony_implicative(
                    logits_np, pred_semi_reg, sp_rel, durs, p_info["prominence"], p_info["is_phrase_end"],
                    genre="pop", harmonic_focus="balanced",
                    onsets_s=onsets, bpm=profile.bpm, warped_durations_s=est_warped_durs,
                )
                preserve_deg = True

            # Common beat-grid harmonic evaluation across all arms
            e_bg, st_bg = harmonic_implication_energy(
                dec_semi, durs, p_info["prominence"], p_info["is_phrase_end"],
                genre="pop", onsets_s=onsets, bpm=profile.bpm, warped_durations_s=est_warped_durs,
            )

            targets = predictions_to_target_spans(
                spans,
                pros["speaker_median_hz"],
                pred_log_dur,
                dec_semi,
                scale=profile.scale,
                register_lift_st=profile.register_lift_st * tess["lift_scale"],
                max_dur_scale=profile.max_dur_scale,
                preserve_decoded_degrees=preserve_deg,
            )
            synth_x, _ = musicalize_waveform(
                sp_ex, sr, targets, t_ex, f0_ex, v_ex,
                backend="parselmouth", apply_duration_warp=True, genre="pop", max_up_st=tess["max_up_st"],
            )
            if idx == 0 and arm == "bpdr_sts_hivd_beatgrid":
                sf.write(samples_dir / "test_0_beatgrid.wav", synth_x, sr, subtype="PCM_24")
                comb = _render_vocal_with_chords(synth_x, sr, bpm=profile.bpm, genre="pop")
                if comb is not None:
                    sf.write(samples_dir / "test_0_beatgrid_combined.wav", comb, sr, subtype="PCM_24")

            m = evaluate_musicalization(sp_ex, synth_x, sr, targets)
            wer = compute_whisper_wer(sp_ex, synth_x, sr)
            ds = evaluate_downstream_harmony(synth_x, sr, bpm=profile.bpm, genre="pop")
            p_conf, p_surp = _pasan_confidence(synth_x, sr, bpm=profile.bpm)

            arm_rows[arm].append({
                "singer_id": rec["singer_id"],
                "song_id": rec["song_id"],
                "e_harm_beatgrid": e_bg,
                "implied_chord_tone_fit": st_bg["implied_chord_tone_fit"],
                "cadence_hit_rate": st_bg["cadence_hit_rate"],
                "plateau_fraction_after": m["plateau_fraction_after"],
                "scale_adherence_after": m["scale_adherence_after"],
                "prosodic_contour_spearman": m["prosodic_contour_spearman"],
                "melodic_interval_std": m["melodic_interval_std_semitones_after"],
                "mfcc_cosine_similarity": m["mfcc_cosine_similarity"],
                "whisper_wer": wer,
                "downstream_chord_tone_ratio": ds.get("chord_tone_ratio"),
                "pasan_root_confidence": p_conf,
                "pasan_root_surprisal": p_surp,
                "latency_s": round(time.perf_counter() - t0, 4),
            })

    metric_keys = [
        "e_harm_beatgrid",
        "implied_chord_tone_fit",
        "cadence_hit_rate",
        "plateau_fraction_after",
        "scale_adherence_after",
        "prosodic_contour_spearman",
        "melodic_interval_std",
        "mfcc_cosine_similarity",
        "whisper_wer",
        "downstream_chord_tone_ratio",
        "pasan_root_confidence",
        "pasan_root_surprisal",
        "latency_s",
    ]
    summary = {
        arm: {k: _bootstrap_ci([r[k] for r in rows], decl["bootstrap_resamples"], decl["seed"]) for k in metric_keys}
        for arm, rows in arm_rows.items()
    }
    wilcoxon_vs_greedy = {
        k: paired_significance_test(
            [r[k] for r in arm_rows["bpdr_sts_hivd_beatgrid"]],
            [r[k] for r in arm_rows["bpdr_sts_greedy"]],
            n_boot=decl["bootstrap_resamples"],
            seed=decl["seed"],
        )
        for k in metric_keys
        if all(r[k] is not None for r in arm_rows["bpdr_sts_hivd_beatgrid"])
        and all(r[k] is not None for r in arm_rows["bpdr_sts_greedy"])
    }
    wilcoxon_vs_phrase = {
        k: paired_significance_test(
            [r[k] for r in arm_rows["bpdr_sts_hivd_beatgrid"]],
            [r[k] for r in arm_rows["bpdr_sts_hivd_phrase"]],
            n_boot=decl["bootstrap_resamples"],
            seed=decl["seed"],
        )
        for k in metric_keys
        if all(r[k] is not None for r in arm_rows["bpdr_sts_hivd_beatgrid"])
        and all(r[k] is not None for r in arm_rows["bpdr_sts_hivd_phrase"])
    }

    # Publication Figure 5
    fig_dir = BPDR_STS_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    labels = [
        "Bar E_harm (↓)",
        "Implied Fit (↑)",
        "Cadence Hit (↑)",
        "Pasan+Rahul\nChord-Tone (↑)",
        "Pasan Root\nConf (↑)",
        "Prosody ρ (↑)",
    ]
    keys = [
        "e_harm_beatgrid",
        "implied_chord_tone_fit",
        "cadence_hit_rate",
        "downstream_chord_tone_ratio",
        "pasan_root_confidence",
        "prosodic_contour_spearman",
    ]
    x_pos = np.arange(len(labels))
    w = 0.26
    arm_specs = [
        ("bpdr_sts_greedy", "Greedy (λ=0.0)", "#94a3b8", -w),
        ("bpdr_sts_hivd_phrase", "HIVD-Phrase (λ=1.4)", "#38bdf8", 0.0),
        ("bpdr_sts_hivd_beatgrid", "HIVD-BeatGrid (λ=1.4)", "#0f766e", w),
    ]
    for arm_name, arm_label, color, offset in arm_specs:
        vals = [summary[arm_name][k]["mean"] for k in keys]
        ax.bar(x_pos + offset, vals, w, label=arm_label, color=color)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Phase 7 Sealed Test: Greedy vs HIVD-Phrase vs HIVD-BeatGrid (n=12 Unseen Singers)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_beatgrid_hivd_ablation.png", dpi=300)
    fig.savefig(fig_dir / "fig5_beatgrid_hivd_ablation.pdf")
    plt.close(fig)

    report = {
        "experiment_id": decl["experiment_id"],
        "declaration_sha256": decl_sha,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "n_test_utterances": len(test_recs),
        "test_singers": decl["sealed_test_singers"],
        "summary_with_95ci": summary,
        "paired_wilcoxon_beatgrid_vs_greedy": wilcoxon_vs_greedy,
        "paired_wilcoxon_beatgrid_vs_phrase": wilcoxon_vs_phrase,
        "per_utterance": arm_rows,
    }
    res_path = out_dir / "phase7_beatgrid_results.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 7 Beat-Grid HIVD results written to: {res_path}")
    for arm in decl["arms"]:
        s = summary[arm]
        print(
            f"  [{arm}] e_harm_bg={s['e_harm_beatgrid']['mean']}, imp_fit={s['implied_chord_tone_fit']['mean']}, "
            f"cad={s['cadence_hit_rate']['mean']}, chord_tone={s['downstream_chord_tone_ratio']['mean']}, "
            f"pasan_conf={s['pasan_root_confidence']['mean']}, prosody={s['prosodic_contour_spearman']['mean']}, "
            f"wer={s['whisper_wer']['mean']}"
        )


if __name__ == "__main__":
    main()
