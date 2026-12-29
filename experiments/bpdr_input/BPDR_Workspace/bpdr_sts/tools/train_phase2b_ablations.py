"""Phase 2b v2 ablation study: expressive diatonic melody + duration sustain + register lift on NUS-48E train/val."""

import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.stats import spearmanr
import torch
import torch.nn as nn

BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts import (
    evaluate_musicalization,
    extract_f0_independent,
    musicalize_waveform,
    plan_heuristic_musical_targets,
    sha256_file,
)
from bpdr_sts.contracts import SyllableSpan
from bpdr_sts.decomposition import analyze_phrase_structure
from bpdr_sts.models import (
    BPDRSTSModel,
    EntangledSTSModel,
    cadential_resolution_loss,
    contour_consistency_loss,
    count_parameters,
    diatonic_degree_ce_loss,
    diatonic_scale_loss,
    interval_variance_loss,
    predictions_to_target_spans,
    spans_to_feature_tensors,
)


def _load_mono_excerpt(path: Path, max_s: float = 15.0) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    max_samples = int(round(max_s * sr))
    if len(x) > max_samples:
        x = x[:max_samples]
    return np.asarray(x, dtype=np.float32), int(sr)


def _prepare_v2_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Recompute speech-only v2 boundary/pitch feature tensors from cached spans (zero target leakage)."""
    prepared: List[Dict[str, Any]] = []
    for it in items:
        spans = [SyllableSpan(**s) for s in it["spans"]]
        total_dur_s = max((sp.offset_s for sp in spans), default=1.0) + 0.1
        xb, xp = spans_to_feature_tensors(spans, total_duration_s=total_dur_s)
        item_copy = dict(it)
        item_copy["xb_v2"] = xb
        item_copy["xp_v2"] = xp
        prepared.append(item_copy)
    return prepared


def _compute_v2_loss(
    model: nn.Module,
    it: Dict[str, Any],
    cfg: Dict[str, Any],
    ortho_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    xb = torch.tensor(it["xb_v2"], dtype=torch.float32).unsqueeze(0)
    xp = torch.tensor(it["xp_v2"], dtype=torch.float32).unsqueeze(0)
    yd = torch.tensor(it["y_log_dur"], dtype=torch.float32).unsqueeze(0)
    yp = torch.tensor(it["y_rel_semi"], dtype=torch.float32).unsqueeze(0)
    m = torch.tensor(it["mask"], dtype=torch.float32).unsqueeze(0)
    sp_rel = xp[..., 0] * 12.0
    is_phrase_end = xb[..., 6]

    pd, pp, deg_logits, ortho = model.forward_with_logits(xb, xp)
    denom = torch.clamp(m.sum(), min=1.0)
    loss_d = (torch.abs(pd - yd) * m).sum() / denom
    loss_p = (torch.abs(pp - yp) * m).sum() / denom
    loss_ce = diatonic_degree_ce_loss(deg_logits, yp, m)
    loss_var = interval_variance_loss(pp, yp, m, min_pitch_std=2.8, min_interval_std=2.2)
    loss_c = contour_consistency_loss(pp, sp_rel, m)
    loss_s = diatonic_scale_loss(pp, m)
    loss_cad = cadential_resolution_loss(pp, is_phrase_end, m)

    loss = (
        loss_d
        + cfg["pitch_loss_weight"] * loss_p
        + cfg.get("degree_ce_weight", 0.25) * loss_ce
        + cfg.get("interval_var_weight", 0.30) * loss_var
        + cfg["contour_weight"] * loss_c
        + cfg["scale_weight"] * loss_s
        + cfg.get("cadence_weight", 0.08) * loss_cad
        + ortho_weight * ortho
    )
    parts = {
        "loss_d": float(loss_d.item()),
        "loss_p": float(loss_p.item()),
        "loss_ce": float(loss_ce.item()),
        "loss_var": float(loss_var.item()),
        "loss_c": float(loss_c.item()),
        "loss_s": float(loss_s.item()),
        "loss_cad": float(loss_cad.item()),
    }
    return loss, parts


def _train_model(
    model: nn.Module,
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    ortho_weight: float,
    ckpt_path: Path,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    best_val_loss = float("inf")
    best_epoch = 0

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for idx in order:
            opt.zero_grad()
            loss, _ = _compute_v2_loss(model, train_items[idx], cfg, ortho_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for it in val_items:
                vloss, _ = _compute_v2_loss(model, it, cfg, 0.0)
                val_loss_sum += float(vloss.item())

        val_loss = val_loss_sum / max(len(val_items), 1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    return {"best_epoch": best_epoch, "best_val_loss": round(best_val_loss, 4)}


def _evaluate_arm(
    arm_name: str,
    val_items: List[Dict[str, Any]],
    model: Optional[nn.Module],
    ablation_mode: str,
    samples_dir: Path,
    excerpt_max_s: float,
) -> Dict[str, Any]:
    dur_maes, pitch_maes, rhos = [], [], []
    lifts, int_stds, pranges, dur_means, end_dur_means = [], [], [], [], []
    synth_metrics_list = []

    for idx, it in enumerate(val_items):
        spans = [SyllableSpan(**s) for s in it["spans"]]
        phrase_info = analyze_phrase_structure(spans)
        is_end = np.array(phrase_info["is_phrase_end"], dtype=bool)
        mask = np.array(it["mask"], dtype=bool)
        yd = np.exp(np.array(it["y_log_dur"], dtype=float))
        yp = np.array(it["y_rel_semi"], dtype=float)
        sp_rel = np.array([s.rel_semitones for s in spans], dtype=float)

        if model is None:
            targets = plan_heuristic_musical_targets(spans, it["speaker_median_hz"])
        else:
            model.eval()
            with torch.no_grad():
                xb = torch.tensor(it["xb_v2"], dtype=torch.float32).unsqueeze(0)
                xp = torch.tensor(it["xp_v2"], dtype=torch.float32).unsqueeze(0)
                pd, pp, _ = model(xb, xp)
                pred_log_dur = pd[0].numpy()
                pred_semi_raw = pp[0].numpy()
            targets = predictions_to_target_spans(
                spans,
                it["speaker_median_hz"],
                pred_log_dur,
                pred_semi_raw,
                ablation_mode=ablation_mode,
            )

        pred_dur = np.array([t.duration_scale for t in targets], dtype=float)
        pred_semi_abs = np.array([12.0 * np.log2(t.target_f0_hz / it["speaker_median_hz"]) for t in targets], dtype=float)
        pred_semi_centered = pred_semi_abs - float(np.median(pred_semi_abs))

        lifts.append(float(np.median(pred_semi_abs)))
        dur_means.append(float(np.mean(pred_dur)))
        if is_end.any():
            end_dur_means.append(float(np.mean(pred_dur[is_end])))
        if len(pred_semi_abs) >= 2:
            int_stds.append(float(np.std(np.diff(pred_semi_abs))))
            pranges.append(float(np.max(pred_semi_abs) - np.min(pred_semi_abs)))

        if mask.any():
            dur_maes.append(float(np.mean(np.abs(pred_dur[mask] - yd[mask]))))
            pitch_maes.append(float(np.mean(np.abs(pred_semi_centered[mask] - yp[mask]))))
        if len(sp_rel) >= 3 and np.std(sp_rel) > 1e-6 and np.std(pred_semi_abs) > 1e-6:
            rho, _ = spearmanr(sp_rel, pred_semi_abs)
            if np.isfinite(rho):
                rhos.append(float(rho))

        # Synthesize 15 s excerpt for all 8 validation utterances (<=20 s NFR phrase budget)
        sp_x, sr = _load_mono_excerpt(Path(it["speech_wav"]), max_s=excerpt_max_s)
        excerpt_targets = [t for t in targets if t.offset_s <= excerpt_max_s]
        if len(excerpt_targets) >= 3:
            t_s, f0_s, v_s, _ = extract_f0_independent(sp_x, sr)
            synth_x, _ = musicalize_waveform(sp_x, sr, excerpt_targets, t_s, f0_s, v_s, backend="parselmouth")
            if idx < 2:
                sf.write(samples_dir / f"val_{idx}_{arm_name}_v2.wav", synth_x, sr, subtype="PCM_24")
            m = evaluate_musicalization(sp_x, synth_x, sr, excerpt_targets)
            synth_metrics_list.append(m)

    return {
        "duration_ratio_mae": round(float(np.mean(dur_maes)), 4) if dur_maes else None,
        "pitch_rel_mae_semitones": round(float(np.mean(pitch_maes)), 4) if pitch_maes else None,
        "contour_spearman": round(float(np.mean(rhos)), 4) if rhos else None,
        "register_lift_semitones_mean": round(float(np.mean(lifts)), 4) if lifts else None,
        "interval_std_semitones_mean": round(float(np.mean(int_stds)), 4) if int_stds else None,
        "pitch_range_semitones_mean": round(float(np.mean(pranges)), 4) if pranges else None,
        "duration_scale_mean": round(float(np.mean(dur_means)), 4) if dur_means else None,
        "phrase_end_dur_scale_mean": round(float(np.mean(end_dur_means)), 4) if end_dur_means else None,
        "waveform_synth_excerpts": len(synth_metrics_list),
        "plateau_fraction_after_mean": round(float(np.mean([m["plateau_fraction_after"] for m in synth_metrics_list])), 4)
        if synth_metrics_list else None,
        "scale_adherence_after_mean": round(float(np.mean([m["scale_adherence_after"] for m in synth_metrics_list])), 4)
        if synth_metrics_list else None,
        "waveform_contour_spearman_mean": round(float(np.mean([m["prosodic_contour_spearman"] for m in synth_metrics_list])), 4)
        if synth_metrics_list else None,
    }


def main() -> None:
    decl_path = BPDR_STS_ROOT / "declarations" / "phase2b_ablation_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    cache_path = BPDR_STS_ROOT / "results" / "phase2" / "paired_features_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert set(cache.keys()) == {"train", "val"}, f"Unexpected splits in cache: {list(cache.keys())}"
    train_items = _prepare_v2_items(cache["train"])
    val_items = _prepare_v2_items(cache["val"])

    out_dir = BPDR_STS_ROOT / "results" / "phase2b"
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    cfg = dict(decl["training"])
    cfg.setdefault("degree_ce_weight", 0.25)
    cfg.setdefault("interval_var_weight", 0.30)
    cfg.setdefault("cadence_weight", 0.08)
    seed = decl["seed"]

    entangled = EntangledSTSModel()
    bpdr_no_ortho = BPDRSTSModel()
    bpdr_v2 = BPDRSTSModel()

    hist_ent = _train_model(entangled, train_items, val_items, cfg, 0.0, out_dir / "entangled_v2.pt", seed)
    hist_no_ortho = _train_model(bpdr_no_ortho, train_items, val_items, cfg, 0.0, out_dir / "bpdr_no_ortho_v2.pt", seed)
    hist_full = _train_model(bpdr_v2, train_items, val_items, cfg, cfg["ortho_weight"], out_dir / "bpdr_v2.pt", seed)

    p_ent = count_parameters(entangled)
    p_bpdr = count_parameters(bpdr_v2)

    excerpt_s = float(decl["waveform_excerpt_max_s"])
    ablation_results = {
        "heuristic": _evaluate_arm("heuristic", val_items, None, "full", samples_dir, excerpt_s),
        "entangled": _evaluate_arm("entangled", val_items, entangled, "full", samples_dir, excerpt_s),
        "bpdr_sts_no_ortho": _evaluate_arm("bpdr_sts_no_ortho", val_items, bpdr_no_ortho, "full", samples_dir, excerpt_s),
        "bpdr_sts_duration_only": _evaluate_arm("bpdr_sts_duration_only", val_items, bpdr_v2, "duration_only", samples_dir, excerpt_s),
        "bpdr_sts_pitch_only": _evaluate_arm("bpdr_sts_pitch_only", val_items, bpdr_v2, "pitch_only", samples_dir, excerpt_s),
        "bpdr_sts_full": _evaluate_arm("bpdr_sts_full", val_items, bpdr_v2, "full", samples_dir, excerpt_s),
    }

    report = {
        "experiment_id": f"{decl['experiment_id']}_v2",
        "declaration_sha256": decl_sha,
        "n_train_utterances": len(train_items),
        "n_val_utterances": len(val_items),
        "parameter_counts": {
            "entangled": p_ent,
            "bpdr_sts": p_bpdr,
            "diff_ratio": round(abs(p_bpdr - p_ent) / max(p_ent, p_bpdr), 4),
        },
        "training_history": {
            "entangled": hist_ent,
            "bpdr_sts_no_ortho": hist_no_ortho,
            "bpdr_sts_full": hist_full,
        },
        "ablation_results": ablation_results,
    }
    res_path = out_dir / "phase2b_v2_ablation_results.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 2b v2 ablation results written to: {res_path}")
    print(f"Params: entangled={p_ent}, bpdr_sts={p_bpdr}, diff_ratio={report['parameter_counts']['diff_ratio']}")
    for arm, metrics in ablation_results.items():
        print(f"  [{arm}] {metrics}")


if __name__ == "__main__":
    main()
