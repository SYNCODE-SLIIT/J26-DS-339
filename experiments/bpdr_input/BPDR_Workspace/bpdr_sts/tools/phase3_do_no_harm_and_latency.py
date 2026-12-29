"""Phase 3 audit: Vocadito (40 tracks) do-no-harm passthrough, latency NFR, & downstream speech.wav check."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import soundfile as sf

WORKSPACE = Path(__file__).resolve().parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts.downstream import evaluate_downstream_harmony
from bpdr_sts.pipeline import process_vocal_file


def main() -> None:
    out_dir = BPDR_STS_ROOT / "results" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    voc_dir = WORKSPACE / "datasets" / "vocadito" / "Audio"
    voc_tracks = sorted(voc_dir.glob("*.wav"), key=lambda p: p.name)

    latencies = []
    status_counts = {}
    max_diffs = []
    per_track = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for wav in voc_tracks:
            res = process_vocal_file(wav, tmp_root / wav.stem, max_s=20.0)
            st = res["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            latencies.append(res["latency_s"])
            if "passthrough_max_abs_diff" in res:
                max_diffs.append(res["passthrough_max_abs_diff"])
            per_track.append({
                "file": wav.name,
                "status": st,
                "plateau_fraction": res["gate"]["plateau_fraction"],
                "latency_s": res["latency_s"],
            })

    # Speech example end-to-end + downstream Pasan/Rahul check
    speech_wav = WORKSPACE / "results" / "studio" / "examples" / "speech.wav"
    sp_out_dir = out_dir / "speech_demo"
    sp_res = process_vocal_file(speech_wav, sp_out_dir, max_s=20.0)

    raw_x, raw_sr = sf.read(speech_wav, dtype="float32")
    if raw_x.ndim > 1:
        raw_x = np.mean(raw_x, axis=1)
    acc_x, acc_sr = sf.read(Path(sp_res["accepted_audio"]), dtype="float32")
    if acc_x.ndim > 1:
        acc_x = np.mean(acc_x, axis=1)

    ds_raw = evaluate_downstream_harmony(raw_x, raw_sr, bpm=100.0, genre="pop")
    ds_bpdr = evaluate_downstream_harmony(acc_x, acc_sr, bpm=100.0, genre="pop")

    report = {
        "schema": "bpdr_sts_phase3_audit/0.1",
        "vocadito_n_tracks": len(voc_tracks),
        "vocadito_status_counts": status_counts,
        "vocadito_unchanged_rate": round(status_counts.get("ACCEPT_UNCHANGED", 0) / max(len(voc_tracks), 1), 4),
        "vocadito_passthrough_max_abs_diff": max(max_diffs) if max_diffs else None,
        "vocadito_latency_s": {
            "p50": round(float(np.percentile(latencies, 50)), 4),
            "p95": round(float(np.percentile(latencies, 95)), 4),
            "max": round(float(np.max(latencies)), 4),
            "passes_30s_nfr": bool(np.max(latencies) < 30.0),
        },
        "speech_example": {
            "status": sp_res["status"],
            "planner": sp_res.get("planner"),
            "latency_s": sp_res["latency_s"],
            "metrics": sp_res["metrics"],
            "downstream_raw": ds_raw,
            "downstream_bpdr_sts": ds_bpdr,
        },
        "vocadito_tracks": per_track,
    }

    rep_path = out_dir / "phase3_do_no_harm_latency.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 3 audit written to: {rep_path}")
    print(f"Vocadito status counts: {status_counts}, latency p50={report['vocadito_latency_s']['p50']}s, max={report['vocadito_latency_s']['max']}s")
    print(f"Speech example downstream raw={ds_raw}, bpdr_sts={ds_bpdr}")


if __name__ == "__main__":
    main()
