"""Read-only forensic verification checks for BPDR / Component 1 debate_room."""
import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "forensic_metrics.json"


def cluster_bootstrap_ci(singer_vals: dict[str, float], n_resamples: int = 1000, seed: int = 339) -> list[float]:
    keys = sorted(singer_vals.keys())
    arr = np.array([singer_vals[k] for k in keys], dtype=float)
    mean_val = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=float)
    n = len(arr)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(np.mean(arr[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(mean_val, 4), round(float(lo), 4), round(float(hi), 4)]


def paired_mde_t(diffs: list[float], alpha: float = 0.05, power: float = 0.80) -> dict[str, float]:
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    sd = float(np.std(arr, ddof=1))
    df = n - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    # Iterative non-central t / normal-approx-refined MDE
    # Standard paired t-test MDE: (t_{1-alpha/2, df} + t_{power, df}) * sd / sqrt(n)
    t_pow = float(stats.t.ppf(power, df))
    mde = (t_crit + t_pow) * sd / math.sqrt(n)
    return {
        "n_clusters": n,
        "mean_diff": round(float(np.mean(arr)), 4),
        "sd_diff": round(sd, 4),
        "se_diff": round(sd / math.sqrt(n), 4),
        "mde_80pct_power_alpha05": round(mde, 4),
    }


def main():
    voc = json.loads((WS / "deliverables/benchmarks/studio_vocadito_benchmark_clean.json").read_text("utf-8"))
    chords = json.loads((WS / "deliverables/benchmarks/downstream_harmony_impact.json").read_text("utf-8"))
    aic = json.loads((WS / "deliverables/benchmarks/aic_dev_evaluation_v0.2.json").read_text("utf-8"))

    # 1. Per-singer window counts and leave-S29-out / leave-S1-out
    by_singer: dict[str, list[dict]] = {}
    for r in voc["rows"]:
        by_singer.setdefault(r["person"], []).append(r)

    window_counts = {s: len(rs) for s, rs in sorted(by_singer.items(), key=lambda kv: (-len(kv[1]), kv[0]))}

    def subset_metrics(excluded: set[str]) -> dict:
        s_v1_nf1, s_pesto_nf1, s_diff_nf1 = {}, {}, {}
        s_v1_of1, s_pesto_of1, s_diff_of1 = {}, {}, {}
        for s, rs in sorted(by_singer.items()):
            if s in excluded:
                continue
            s_v1_nf1[s] = float(np.mean([r["studio_v1_note_f1"] for r in rs]))
            s_pesto_nf1[s] = float(np.mean([r["pesto_notes_from_track_note_f1"] for r in rs]))
            s_diff_nf1[s] = s_v1_nf1[s] - s_pesto_nf1[s]
            s_v1_of1[s] = float(np.mean([r["studio_v1_onset_f1"] for r in rs]))
            s_pesto_of1[s] = float(np.mean([r["pesto_notes_from_track_onset_f1"] for r in rs]))
            s_diff_of1[s] = s_v1_of1[s] - s_pesto_of1[s]
        return {
            "n_singers": len(s_v1_nf1),
            "n_windows": sum(len(rs) for s, rs in by_singer.items() if s not in excluded),
            "studio_v1_note_f1": cluster_bootstrap_ci(s_v1_nf1),
            "pesto_note_f1": cluster_bootstrap_ci(s_pesto_nf1),
            "diff_note_f1": cluster_bootstrap_ci(s_diff_nf1),
            "studio_v1_onset_f1": cluster_bootstrap_ci(s_v1_of1),
            "pesto_onset_f1": cluster_bootstrap_ci(s_pesto_of1),
            "diff_onset_f1": cluster_bootstrap_ci(s_diff_of1),
        }

    # 2. MDE calculations across G=14 singer clusters
    full_v1_minus_pesto_nf1 = [
        float(np.mean([r["studio_v1_note_f1"] - r["pesto_notes_from_track_note_f1"] for r in rs]))
        for _, rs in sorted(by_singer.items())
    ]

    chords_by_singer: dict[str, list[dict]] = {}
    for r in chords["rows"]:
        chords_by_singer.setdefault(r["singer"], []).append(r)
    chord_v1_minus_pyin = [
        float(np.mean([r["studio_v1"] - r["pyin_4096"] for r in rs]))
        for _, rs in sorted(chords_by_singer.items())
    ]

    # 3. Algebraic reproduction of frame_only ~7.48 c MAE under leaked ref_anchor_cents
    rng = np.random.default_rng(339)
    n_sim = 200000
    target_corr = rng.uniform(-35.0, 35.0, size=n_sim)
    loc_noise = rng.normal(0.0, 13.5, size=n_sim)
    # sem_dev_norm = (sung - (ref + loc_noise)) / 100 = (-target_corr - loc_noise) / 100
    # forward(): local_ac_corr_cents = -sem_dev_norm * 100 * 0.75 = 0.75 * (target_corr + loc_noise)
    # correction = tanh(local_ac_corr_cents / 95.0) * 150.0
    raw_corr = 0.75 * (target_corr + loc_noise)
    pred_corr = np.tanh(raw_corr / 95.0) * 150.0
    sim_mae_detuned = float(np.mean(np.abs(pred_corr - target_corr)))
    # On clean View A (target_corr == 0):
    raw_clean = 0.75 * loc_noise
    pred_clean = np.tanh(raw_clean / 95.0) * 150.0
    sim_mae_clean = float(np.mean(np.abs(pred_clean)))

    # 4. AIC K=5 pitch EIG check
    pitch_paired = aic["v64_pitch"]["paired_eig_comparisons"]
    boundary_paired = aic["vocadito"]["paired_eig_comparisons_note_f1"]

    res = {
        "vocadito_window_counts_by_singer": window_counts,
        "vocadito_sensitivity": {
            "all_14_singers": subset_metrics(set()),
            "leave_S29_out": subset_metrics({"S29"}),
            "leave_S1_out": subset_metrics({"S1"}),
            "leave_S29_and_S1_out": subset_metrics({"S29", "S1"}),
        },
        "power_mde_14_clusters": {
            "note_f1_studio_v1_minus_pesto": paired_mde_t(full_v1_minus_pesto_nf1),
            "chord_agreement_studio_v1_minus_pyin4096": paired_mde_t(chord_v1_minus_pyin),
        },
        "frame_only_leakage_algebraic_sim": {
            "assumed_loc_noise_std_c": 13.5,
            "ac_res_weight": 0.75,
            "sim_detuned_mae_c": round(sim_mae_detuned, 2),
            "sim_clean_mae_c": round(sim_mae_clean, 2),
            "observed_frame_only_mae_c": 7.48,
        },
        "aic_paired_eig_check": {
            "pitch_K3": pitch_paired["K=3"],
            "pitch_K5": pitch_paired["K=5"],
            "boundary_oracle_K3": boundary_paired["oracle_A1"]["K=3"],
            "boundary_noisy_K3": boundary_paired["noisy_A2"]["K=3"],
        },
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
