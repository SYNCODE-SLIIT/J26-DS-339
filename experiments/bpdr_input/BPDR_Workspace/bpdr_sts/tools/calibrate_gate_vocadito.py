"""Pre-registered calibration of speech_plateau_threshold on Vocadito (40 tracks, 29 singers) vs speech."""

import csv
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import soundfile as sf

WORKSPACE = Path(__file__).resolve().parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts import compute_plateau_fraction, extract_f0_independent, sha256_file


def _load_mono(path: Path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    return np.asarray(x, dtype=np.float32), int(sr)


def main() -> None:
    decl_path = BPDR_STS_ROOT / "declarations" / "phase1_gate_calibration_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    meta_path = WORKSPACE / decl["inputs"]["vocadito_metadata"]
    singer_by_track: Dict[str, str] = {}
    with meta_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            singer_by_track[f"vocadito_{row['track_id']}.wav"] = row["singer_id"]

    voc_dir = WORKSPACE / decl["inputs"]["vocadito_audio_dir"]
    voc_records: List[Dict] = []
    for wav_path in sorted(voc_dir.glob("*.wav"), key=lambda p: p.name):
        x, sr = _load_mono(wav_path)
        t, f0, v, tracker = extract_f0_independent(x, sr)
        plat = compute_plateau_fraction(t, f0, v)
        voc_records.append({
            "file": wav_path.name,
            "singer_id": singer_by_track.get(wav_path.name, "unknown"),
            "plateau_fraction": round(plat, 4),
            "voiced_ratio": round(float(np.mean(v)) if len(v) else 0.0, 4),
            "tracker": tracker,
        })

    # Singer-level aggregation (mean plateau_fraction per singer)
    by_singer: Dict[str, List[float]] = {}
    for r in voc_records:
        by_singer.setdefault(r["singer_id"], []).append(r["plateau_fraction"])
    singer_means = [float(np.mean(vals)) for vals in by_singer.values()]
    track_plats = [r["plateau_fraction"] for r in voc_records]

    clean_hum_path = WORKSPACE / decl["inputs"]["clean_hum_example"]
    ch_x, ch_sr = _load_mono(clean_hum_path)
    ch_t, ch_f0, ch_v, _ = extract_f0_independent(ch_x, ch_sr)
    clean_hum_plat = compute_plateau_fraction(ch_t, ch_f0, ch_v)

    speech_records: List[Dict] = []
    for sp_rel in decl["inputs"]["speech_examples"]:
        sp_path = WORKSPACE / sp_rel
        sx, ssr = _load_mono(sp_path)
        st, sf0, sv, tracker = extract_f0_independent(sx, ssr)
        splat = compute_plateau_fraction(st, sf0, sv)
        speech_records.append({
            "file": sp_rel,
            "plateau_fraction": round(splat, 4),
            "voiced_ratio": round(float(np.mean(sv)) if len(sv) else 0.0, 4),
            "tracker": tracker,
        })

    max_speech_plat = max(r["plateau_fraction"] for r in speech_records)
    min_voc_plat = min(track_plats)
    p5_voc_plat = float(np.percentile(track_plats, 5))

    sweep = []
    for thr in np.round(np.arange(0.08, 0.31, 0.01), 2):
        sp_det = sum(1 for r in speech_records if r["plateau_fraction"] < thr) / len(speech_records)
        voc_fp = sum(1 for p in track_plats if p < thr) / len(track_plats)
        sweep.append({
            "threshold": float(thr),
            "speech_detection_rate": round(sp_det, 4),
            "vocadito_false_musicalization_rate": round(voc_fp, 4),
            "clean_hum_accepted": bool(clean_hum_plat >= thr),
        })

    # Choose midpoint between max_speech_plat and min(p5_voc_plat, clean_hum_plat) if separable
    upper_anchor = min(p5_voc_plat, clean_hum_plat)
    if max_speech_plat < upper_anchor:
        recommended_thr = round(0.5 * (max_speech_plat + upper_anchor), 3)
        separable = True
    else:
        # Fallback: highest threshold with 100% speech detection and minimal Vocadito false positives
        valid = [row for row in sweep if row["speech_detection_rate"] == 1.0]
        if valid:
            best = min(valid, key=lambda row: (row["vocadito_false_musicalization_rate"], -row["threshold"]))
            recommended_thr = best["threshold"]
        else:
            recommended_thr = round(max_speech_plat + 0.02, 3)
        separable = False

    out_dir = BPDR_STS_ROOT / "results" / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment_id": decl["experiment_id"],
        "declaration_sha256": decl_sha,
        "vocadito_summary": {
            "n_tracks": len(voc_records),
            "n_singers": len(by_singer),
            "track_min": round(float(np.min(track_plats)), 4),
            "track_p5": round(p5_voc_plat, 4),
            "track_p10": round(float(np.percentile(track_plats, 10)), 4),
            "track_median": round(float(np.median(track_plats)), 4),
            "track_p95": round(float(np.percentile(track_plats, 95)), 4),
            "track_max": round(float(np.max(track_plats)), 4),
            "singer_mean_min": round(float(np.min(singer_means)), 4),
            "singer_mean_median": round(float(np.median(singer_means)), 4),
        },
        "clean_hum_plateau_fraction": round(clean_hum_plat, 4),
        "speech_records": speech_records,
        "max_speech_plateau_fraction": round(max_speech_plat, 4),
        "cleanly_separable": separable,
        "recommended_speech_plateau_threshold": recommended_thr,
        "threshold_sweep": sweep,
        "vocadito_tracks": voc_records,
    }
    out_path = out_dir / "gate_calibration_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Gate calibration report written to: {out_path}")
    print(
        f"Vocadito (n={len(voc_records)}, {len(by_singer)} singers) min={report['vocadito_summary']['track_min']}, "
        f"p5={report['vocadito_summary']['track_p5']}, median={report['vocadito_summary']['track_median']}"
    )
    print(f"clean_hum={report['clean_hum_plateau_fraction']}, max_speech={report['max_speech_plateau_fraction']}")
    print(f"Cleanly separable={separable}, recommended_threshold={recommended_thr}")


if __name__ == "__main__":
    main()
