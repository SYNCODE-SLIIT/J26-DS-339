"""Phase 2c pre-registered 3-seed architecture comparison: entangled vs bpdr_bigru vs bpdr_cnn_bigru."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts import sha256_file
from bpdr_sts.contracts import SyllableSpan
from bpdr_sts.models import (
    build_model,
    cadential_resolution_loss,
    contour_consistency_loss,
    count_parameters,
    diatonic_degree_ce_loss,
    diatonic_scale_loss,
    interval_variance_loss,
    predictions_to_target_spans,
    spans_to_feature_tensors,
)


def _prepare_v2_items(items: List[Dict[str, Any]], sealed_singers: set) -> List[Dict[str, Any]]:
    """Recompute speech-only v2 boundary/pitch feature tensors from cached spans (zero target leakage)."""
    prepared: List[Dict[str, Any]] = []
    for it in items:
        singer = str(it.get("singer_id", "")).upper()
        if singer in sealed_singers:
            raise RuntimeError(f"Data leakage guard triggered: sealed test singer '{singer}' found in cache!")
        spans = [SyllableSpan(**s) for s in it["spans"]]
        total_dur_s = max((sp.offset_s for sp in spans), default=1.0) + 0.1
        xb, xp = spans_to_feature_tensors(spans, total_duration_s=total_dur_s)
        item_copy = dict(it)
        item_copy["xb_t"] = torch.tensor(xb, dtype=torch.float32).unsqueeze(0)
        item_copy["xp_t"] = torch.tensor(xp, dtype=torch.float32).unsqueeze(0)
        item_copy["yd_t"] = torch.tensor(it["y_log_dur"], dtype=torch.float32).unsqueeze(0)
        item_copy["yp_t"] = torch.tensor(it["y_rel_semi"], dtype=torch.float32).unsqueeze(0)
        item_copy["m_t"] = torch.tensor(it["mask"], dtype=torch.float32).unsqueeze(0)
        item_copy["spans_obj"] = spans
        prepared.append(item_copy)
    return prepared


def _compute_v2_loss(
    model: nn.Module,
    it: Dict[str, Any],
    cfg: Dict[str, Any],
    ortho_weight: float,
) -> torch.Tensor:
    xb = it["xb_t"]
    xp = it["xp_t"]
    yd = it["yd_t"]
    yp = it["yp_t"]
    m = it["m_t"]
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

    return (
        loss_d
        + cfg["pitch_loss_weight"] * loss_p
        + cfg["degree_ce_weight"] * loss_ce
        + cfg["interval_var_weight"] * loss_var
        + cfg["contour_weight"] * loss_c
        + cfg["scale_weight"] * loss_s
        + cfg["cadence_weight"] * loss_cad
        + ortho_weight * ortho
    )


def _train_single_run(
    arch: str,
    seed: int,
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    ckpt_path: Path,
) -> Tuple[nn.Module, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    model = build_model(arch)
    ortho_weight = 0.0 if arch == "entangled" else float(cfg["ortho_weight"])
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    grad_clip = float(cfg.get("grad_clip_norm", 1.0))

    best_val_loss = float("inf")
    best_epoch = 0
    t0 = time.perf_counter()

    for ep in range(1, int(cfg["epochs"]) + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for idx in order:
            opt.zero_grad()
            loss = _compute_v2_loss(model, train_items[idx], cfg, ortho_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for it in val_items:
                vloss = _compute_v2_loss(model, it, cfg, 0.0)
                val_loss_sum += float(vloss.item())

        val_loss = val_loss_sum / max(len(val_items), 1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            torch.save(
                {"arch": arch, "seed": seed, "state_dict": model.state_dict()},
                ckpt_path,
            )

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(raw_ckpt["state_dict"])
    elapsed_s = time.perf_counter() - t0
    return model, {
        "best_epoch": best_epoch,
        "val_loss": round(best_val_loss, 4),
        "train_seconds": round(elapsed_s, 2),
        "checkpoint": str(ckpt_path),
    }


def _evaluate_val_metrics(model: nn.Module, val_items: List[Dict[str, Any]]) -> Dict[str, float]:
    dur_maes: List[float] = []
    pitch_maes: List[float] = []
    int_stds: List[float] = []
    rhos: List[float] = []

    model.eval()
    for it in val_items:
        spans = it["spans_obj"]
        mask = np.array(it["mask"], dtype=bool)
        yd = np.exp(np.array(it["y_log_dur"], dtype=float))
        yp = np.array(it["y_rel_semi"], dtype=float)
        sp_rel = np.array([s.rel_semitones for s in spans], dtype=float)

        with torch.no_grad():
            pd, pp, _ = model(it["xb_t"], it["xp_t"])
            pred_log_dur = pd[0].numpy()
            pred_semi_raw = pp[0].numpy()

        targets = predictions_to_target_spans(
            spans,
            it["speaker_median_hz"],
            pred_log_dur,
            pred_semi_raw,
            ablation_mode="full",
        )
        pred_dur = np.array([t.duration_scale for t in targets], dtype=float)
        pred_semi_abs = np.array(
            [12.0 * np.log2(t.target_f0_hz / it["speaker_median_hz"]) for t in targets],
            dtype=float,
        )
        pred_semi_centered = pred_semi_abs - float(np.median(pred_semi_abs))

        if len(pred_semi_abs) >= 2:
            int_stds.append(float(np.std(np.diff(pred_semi_abs))))
        if mask.any():
            dur_maes.append(float(np.mean(np.abs(pred_dur[mask] - yd[mask]))))
            pitch_maes.append(float(np.mean(np.abs(pred_semi_centered[mask] - yp[mask]))))
        if len(sp_rel) >= 3 and np.std(sp_rel) > 1e-6 and np.std(pred_semi_abs) > 1e-6:
            rho, _ = spearmanr(sp_rel, pred_semi_abs)
            if np.isfinite(rho):
                rhos.append(float(rho))

    return {
        "dur_mae": round(float(np.mean(dur_maes)), 4) if dur_maes else float("nan"),
        "pitch_mae": round(float(np.mean(pitch_maes)), 4) if pitch_maes else float("nan"),
        "interval_std": round(float(np.mean(int_stds)), 4) if int_stds else float("nan"),
        "contour_spearman": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
    }


def _worker_train_and_eval(
    args: Tuple[str, int, str, Dict[str, Any], List[str], str]
) -> Dict[str, Any]:
    """Top-level worker for parallel (arch, seed) training on CPU."""
    arch, seed, cache_path_str, cfg, sealed_list, ckpt_path_str = args
    torch.set_num_threads(1)
    cache = json.loads(Path(cache_path_str).read_text(encoding="utf-8"))
    sealed_singers = {s.upper() for s in sealed_list}
    train_items = _prepare_v2_items(cache["train"], sealed_singers)
    val_items = _prepare_v2_items(cache["val"], sealed_singers)
    model, train_info = _train_single_run(arch, seed, train_items, val_items, cfg, Path(ckpt_path_str))
    val_metrics = _evaluate_val_metrics(model, val_items)
    return {
        "arch": arch,
        "seed": seed,
        **train_info,
        **val_metrics,
    }


def _aggregate_seed_metrics(runs: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=0)), 4),
        }
    return summary


def main() -> None:
    torch.set_num_threads(1)
    t_total = time.perf_counter()
    decl_path = BPDR_STS_ROOT / "declarations" / "phase2c_multiseed_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    cache_path = BPDR_STS_ROOT / "results" / "phase2" / "paired_features_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert set(cache.keys()) == {"train", "val"}, f"Unexpected splits in cache: {list(cache.keys())}"

    sealed_list = list(decl.get("sealed_test_singers", ["JTAN", "VKOW", "ZHIY"]))
    sealed_singers = {s.upper() for s in sealed_list}
    # Verify data leakage guard upfront in main process
    n_train = len(_prepare_v2_items(cache["train"], sealed_singers))
    n_val = len(_prepare_v2_items(cache["val"], sealed_singers))

    out_dir = BPDR_STS_ROOT / "results" / "phase2c"
    out_dir.mkdir(parents=True, exist_ok=True)

    architectures: List[str] = list(decl["architectures"])
    seeds: List[int] = [int(s) for s in decl["seeds"]]
    cfg: Dict[str, Any] = dict(decl["training"])

    param_counts: Dict[str, int] = {arch: count_parameters(build_model(arch)) for arch in architectures}
    max_p = max(param_counts.values())
    min_p = min(param_counts.values())
    max_diff_ratio = round((max_p - min_p) / max_p, 4)
    assert max_diff_ratio <= float(cfg["max_param_diff_ratio"]), (
        f"Parameter parity violated: {param_counts} (diff_ratio={max_diff_ratio})"
    )

    jobs: List[Tuple[str, int, str, Dict[str, Any], List[str], str]] = []
    for arch in architectures:
        for seed in seeds:
            ckpt_path = out_dir / f"{arch}_seed{seed}.pt"
            jobs.append((arch, seed, str(cache_path), cfg, sealed_list, str(ckpt_path)))

    max_workers = min(len(jobs), max(1, os.cpu_count() or 4))
    print(
        f"Phase 2c multiseed training: {len(architectures)} archs x {len(seeds)} seeds, "
        f"epochs={cfg['epochs']}, workers={max_workers}",
        flush=True,
    )
    print(f"Parameter counts: {param_counts} (max_diff_ratio={max_diff_ratio})", flush=True)

    per_arch_runs: Dict[str, List[Dict[str, Any]]] = {arch: [] for arch in architectures}
    metric_keys = ["val_loss", "dur_mae", "pitch_mae", "interval_std", "contour_spearman"]

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_worker_train_and_eval, job) for job in jobs]
        for fut in as_completed(futures):
            run_record = fut.result()
            per_arch_runs[run_record["arch"]].append(run_record)
            print(
                f"  [{run_record['arch']} seed={run_record['seed']}] ep={run_record['best_epoch']} "
                f"val_loss={run_record['val_loss']:.4f} dur_mae={run_record['dur_mae']:.4f} "
                f"pitch_mae={run_record['pitch_mae']:.4f} int_std={run_record['interval_std']:.4f} "
                f"rho={run_record['contour_spearman']:.4f} ({run_record['train_seconds']:.1f}s)",
                flush=True,
            )

    for arch in architectures:
        per_arch_runs[arch].sort(key=lambda r: r["seed"])

    summary_by_arch: Dict[str, Dict[str, Dict[str, float]]] = {
        arch: _aggregate_seed_metrics(runs, metric_keys) for arch, runs in per_arch_runs.items()
    }

    bpdr_archs = [a for a in architectures if a != "entangled"]
    winning_bpdr_arch = min(bpdr_archs, key=lambda a: summary_by_arch[a]["val_loss"]["mean"])
    best_bpdr_run = min(per_arch_runs[winning_bpdr_arch], key=lambda r: r["val_loss"])
    best_entangled_run = min(per_arch_runs["entangled"], key=lambda r: r["val_loss"])

    bpdr_best_path = out_dir / "bpdr_best_v2_1.pt"
    entangled_best_path = out_dir / "entangled_best_v2_1.pt"
    shutil.copy2(Path(best_bpdr_run["checkpoint"]), bpdr_best_path)
    shutil.copy2(Path(best_entangled_run["checkpoint"]), entangled_best_path)

    report: Dict[str, Any] = {
        "experiment_id": decl["experiment_id"],
        "version": decl["version"],
        "declaration_sha256": decl_sha,
        "n_train_utterances": n_train,
        "n_val_utterances": n_val,
        "splits_used": ["train", "val"],
        "splits_sealed": decl["splits_sealed"],
        "seeds": seeds,
        "epochs": int(cfg["epochs"]),
        "parameter_counts": {
            **param_counts,
            "max_diff_ratio": max_diff_ratio,
        },
        "winning_arch": winning_bpdr_arch,
        "best_checkpoints": {
            "bpdr_best_v2_1": {
                "path": str(bpdr_best_path),
                "arch": winning_bpdr_arch,
                "source_seed": best_bpdr_run["seed"],
                "source_checkpoint": best_bpdr_run["checkpoint"],
                "val_loss": best_bpdr_run["val_loss"],
            },
            "entangled_best_v2_1": {
                "path": str(entangled_best_path),
                "arch": "entangled",
                "source_seed": best_entangled_run["seed"],
                "source_checkpoint": best_entangled_run["checkpoint"],
                "val_loss": best_entangled_run["val_loss"],
            },
        },
        "summary_mean_std": summary_by_arch,
        "per_seed_runs": per_arch_runs,
        "total_runtime_seconds": round(time.perf_counter() - t_total, 2),
    }

    res_path = out_dir / "phase2c_multiseed_results.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nPhase 2c results written to: {res_path}", flush=True)
    print(f"Winning BPDR arch: {winning_bpdr_arch} -> {bpdr_best_path}", flush=True)
    print(f"Best Entangled -> {entangled_best_path}", flush=True)
    for arch in architectures:
        s = summary_by_arch[arch]
        print(
            f"  [{arch}] val_loss={s['val_loss']['mean']:.4f}+/-{s['val_loss']['std']:.4f} | "
            f"dur_mae={s['dur_mae']['mean']:.4f}+/-{s['dur_mae']['std']:.4f} | "
            f"pitch_mae={s['pitch_mae']['mean']:.4f}+/-{s['pitch_mae']['std']:.4f} | "
            f"int_std={s['interval_std']['mean']:.4f}+/-{s['interval_std']['std']:.4f} | "
            f"rho={s['contour_spearman']['mean']:.4f}+/-{s['contour_spearman']['std']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
