"""Phase 2 pre-registered training & validation comparison: Heuristic vs Entangled vs BPDR-STS."""

import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
from scipy.stats import spearmanr
import torch
import torch.nn as nn

WORKSPACE = Path(__file__).resolve().parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts import (
    evaluate_musicalization,
    extract_disentangled_prosody,
    extract_f0_independent,
    musicalize_waveform,
    plan_heuristic_musical_targets,
    sha256_file,
)
from bpdr_sts.dataset import extract_paired_alignment_example
from bpdr_sts.models import (
    BPDRSTSModel,
    EntangledSTSModel,
    count_parameters,
    predictions_to_target_spans,
    spans_to_feature_tensors,
)


def _load_mono(path: Path) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    return np.asarray(x, dtype=np.float32), int(sr)


def _build_or_load_cache(manifest: Dict[str, Any], cache_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    # Strictly load ONLY train and val splits; test / cross_dataset_test are never touched
    data: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    for rec in manifest["records"]:
        split = rec["split"]
        if split not in ("train", "val"):
            continue
        sp_x, sr = _load_mono(Path(rec["speech_wav"]))
        sg_x, sg_sr = _load_mono(Path(rec["sing_wav"]))
        if sr != sg_sr:
            continue

        t_sp, f0_sp, v_sp, _ = extract_f0_independent(sp_x, sr)
        sp_pros = extract_disentangled_prosody(sp_x, sr, t_sp, f0_sp, v_sp)
        aligned = extract_paired_alignment_example(sp_x, sg_x, sr)

        spans = sp_pros["spans"]
        if len(spans) < 3 or len(aligned["alignment_pairs"]) < 2:
            continue

        # Map aligned singing targets back onto speech span sequence
        pair_by_sp_id = {p["speech_span_id"]: p for p in aligned["alignment_pairs"]}
        xb, xp = spans_to_feature_tensors(spans, total_duration_s=len(sp_x) / sr)

        y_log_dur = np.zeros(len(spans), dtype=np.float32)
        y_rel_semi = np.zeros(len(spans), dtype=np.float32)
        mask = np.zeros(len(spans), dtype=np.float32)
        for idx, sp in enumerate(spans):
            if sp.span_id in pair_by_sp_id:
                p = pair_by_sp_id[sp.span_id]
                y_log_dur[idx] = float(np.log(np.clip(p["duration_ratio"], 0.5, 3.0)))
                y_rel_semi[idx] = float(np.clip(p["sing_rel_semitones"], -15.0, 15.0))
                mask[idx] = 1.0

        data[split].append({
            "singer_id": rec["singer_id"],
            "song_id": rec["song_id"],
            "speech_wav": rec["speech_wav"],
            "sr": sr,
            "speaker_median_hz": sp_pros["speaker_median_hz"],
            "spans": [s.to_dict() for s in spans],
            "xb": xb.tolist(),
            "xp": xp.tolist(),
            "y_log_dur": y_log_dur.tolist(),
            "y_rel_semi": y_rel_semi.tolist(),
            "mask": mask.tolist(),
        })

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _train_model(
    model: nn.Module,
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    epochs: int,
    lr: float,
    ortho_weight: float,
    ckpt_path: Path,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_loss = float("inf")
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        tr_loss_sum = 0.0
        for idx in order:
            it = train_items[idx]
            xb = torch.tensor(it["xb"], dtype=torch.float32).unsqueeze(0)
            xp = torch.tensor(it["xp"], dtype=torch.float32).unsqueeze(0)
            yd = torch.tensor(it["y_log_dur"], dtype=torch.float32).unsqueeze(0)
            yp = torch.tensor(it["y_rel_semi"], dtype=torch.float32).unsqueeze(0)
            m = torch.tensor(it["mask"], dtype=torch.float32).unsqueeze(0)

            opt.zero_grad()
            pd, pp, ortho = model(xb, xp)
            denom = torch.clamp(m.sum(), min=1.0)
            loss_d = (torch.abs(pd - yd) * m).sum() / denom
            loss_p = (torch.abs(pp - yp) * m).sum() / denom
            loss = loss_d + 0.15 * loss_p + ortho_weight * ortho
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for it in val_items:
                xb = torch.tensor(it["xb"], dtype=torch.float32).unsqueeze(0)
                xp = torch.tensor(it["xp"], dtype=torch.float32).unsqueeze(0)
                yd = torch.tensor(it["y_log_dur"], dtype=torch.float32).unsqueeze(0)
                yp = torch.tensor(it["y_rel_semi"], dtype=torch.float32).unsqueeze(0)
                m = torch.tensor(it["mask"], dtype=torch.float32).unsqueeze(0)
                pd, pp, ortho = model(xb, xp)
                denom = torch.clamp(m.sum(), min=1.0)
                loss_d = (torch.abs(pd - yd) * m).sum() / denom
                loss_p = (torch.abs(pp - yp) * m).sum() / denom
                val_loss_sum += float((loss_d + 0.15 * loss_p).item())

        val_loss = val_loss_sum / max(len(val_items), 1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    return {"best_epoch": best_epoch, "best_val_loss": round(best_val_loss, 4)}


def _evaluate_val(
    name: str,
    val_items: List[Dict[str, Any]],
    model: nn.Module | None,
    samples_dir: Path,
    max_synth: int = 3,
) -> Dict[str, Any]:
    from bpdr_sts.contracts import SyllableSpan

    dur_maes, pitch_maes, rhos = [], [], []
    synth_metrics_list = []

    for idx, it in enumerate(val_items):
        spans = [SyllableSpan(**s) for s in it["spans"]]
        mask = np.array(it["mask"], dtype=bool)
        yd = np.exp(np.array(it["y_log_dur"], dtype=float))
        yp = np.array(it["y_rel_semi"], dtype=float)
        sp_rel = np.array([s.rel_semitones for s in spans], dtype=float)

        if model is None:
            targets = plan_heuristic_musical_targets(spans, it["speaker_median_hz"])
            pred_dur = np.array([t.duration_scale for t in targets], dtype=float)
            pred_semi = np.array([12.0 * np.log2(t.target_f0_hz / it["speaker_median_hz"]) for t in targets], dtype=float)
            pred_log_dur = np.log(np.clip(pred_dur, 0.5, 2.5))
        else:
            model.eval()
            with torch.no_grad():
                xb = torch.tensor(it["xb"], dtype=torch.float32).unsqueeze(0)
                xp = torch.tensor(it["xp"], dtype=torch.float32).unsqueeze(0)
                pd, pp, _ = model(xb, xp)
                pred_log_dur = pd[0].numpy()
                pred_semi = pp[0].numpy()
                pred_dur = np.clip(np.exp(pred_log_dur), 0.75, 2.0)
            targets = predictions_to_target_spans(spans, it["speaker_median_hz"], pred_log_dur, pred_semi)

        if mask.any():
            dur_maes.append(float(np.mean(np.abs(pred_dur[mask] - yd[mask]))))
            pitch_maes.append(float(np.mean(np.abs(pred_semi[mask] - yp[mask]))))
        if len(sp_rel) >= 3 and np.std(sp_rel) > 1e-6 and np.std(pred_semi) > 1e-6:
            rho, _ = spearmanr(sp_rel, pred_semi)
            if np.isfinite(rho):
                rhos.append(float(rho))

        if idx < max_synth:
            sp_x, sr = _load_mono(Path(it["speech_wav"]))
            t_s, f0_s, v_s, _ = extract_f0_independent(sp_x, sr)
            synth_x, _ = musicalize_waveform(sp_x, sr, targets, t_s, f0_s, v_s, backend="parselmouth")
            out_wav = samples_dir / f"val_{idx}_{name}.wav"
            sf.write(out_wav, synth_x, sr, subtype="PCM_24")
            m = evaluate_musicalization(sp_x, synth_x, sr, targets)
            synth_metrics_list.append(m)

    return {
        "duration_ratio_mae": round(float(np.mean(dur_maes)), 4) if dur_maes else None,
        "pitch_rel_mae_semitones": round(float(np.mean(pitch_maes)), 4) if pitch_maes else None,
        "contour_spearman": round(float(np.mean(rhos)), 4) if rhos else None,
        "waveform_synth_samples": len(synth_metrics_list),
        "plateau_fraction_after_mean": round(float(np.mean([m["plateau_fraction_after"] for m in synth_metrics_list])), 4)
        if synth_metrics_list else None,
        "scale_adherence_after_mean": round(float(np.mean([m["scale_adherence_after"] for m in synth_metrics_list])), 4)
        if synth_metrics_list else None,
        "waveform_contour_spearman_mean": round(float(np.mean([m["prosodic_contour_spearman"] for m in synth_metrics_list])), 4)
        if synth_metrics_list else None,
    }


def main() -> None:
    decl_path = BPDR_STS_ROOT / "declarations" / "phase2_training_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    manifest_path = BPDR_STS_ROOT / "results" / "phase1" / "paired_corpora_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_dir = BPDR_STS_ROOT / "results" / "phase2"
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    cache = _build_or_load_cache(manifest, out_dir / "paired_features_cache.json")
    train_items, val_items = cache["train"], cache["val"]

    entangled = EntangledSTSModel()
    bpdr = BPDRSTSModel()
    p_ent, p_bpdr = count_parameters(entangled), count_parameters(bpdr)

    tr_cfg = decl["training"]
    ent_hist = _train_model(
        entangled, train_items, val_items, tr_cfg["epochs"], tr_cfg["learning_rate"], 0.0, out_dir / "entangled_best.pt", decl["seed"]
    )
    bpdr_hist = _train_model(
        bpdr, train_items, val_items, tr_cfg["epochs"], tr_cfg["learning_rate"], tr_cfg["ortho_weight"], out_dir / "bpdr_sts_best.pt", decl["seed"]
    )

    res = {
        "experiment_id": decl["experiment_id"],
        "declaration_sha256": decl_sha,
        "split_policy": manifest.get("split_policy"),
        "n_train_utterances": len(train_items),
        "n_val_utterances": len(val_items),
        "parameter_counts": {
            "entangled": p_ent,
            "bpdr_sts": p_bpdr,
            "diff_ratio": round(abs(p_bpdr - p_ent) / max(p_ent, p_bpdr), 4),
        },
        "training_history": {"entangled": ent_hist, "bpdr_sts": bpdr_hist},
        "validation_results": {
            "heuristic": _evaluate_val("heuristic", val_items, None, samples_dir),
            "entangled": _evaluate_val("entangled", val_items, entangled, samples_dir),
            "bpdr_sts": _evaluate_val("bpdr_sts", val_items, bpdr, samples_dir),
        },
    }
    res_path = out_dir / "phase2_dev_results.json"
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Phase 2 dev results written to: {res_path}")
    print(f"Params: entangled={p_ent}, bpdr_sts={p_bpdr}")
    for k, v in res["validation_results"].items():
        print(f"  [{k}] {v}")


if __name__ == "__main__":
    main()
