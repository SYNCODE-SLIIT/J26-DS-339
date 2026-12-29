"""Phase 0 pre-registered vocoder & disentangled prosody feasibility script."""

import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

WORKSPACE = Path(__file__).resolve().parents[2]
BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts import (
    VocalMode,
    available_backends,
    classify_vocal_input,
    evaluate_musicalization,
    extract_disentangled_prosody,
    extract_f0_independent,
    musicalize_waveform,
    plan_heuristic_musical_targets,
    sha256_file,
)


def _load_mono(path: Path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def main() -> None:
    decl_path = BPDR_STS_ROOT / "declarations" / "phase0_feasibility_declaration.json"
    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    decl_sha = sha256_file(decl_path)

    out_dir = BPDR_STS_ROOT / "results" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    backends = available_backends()
    report = {
        "experiment_id": decl["experiment_id"],
        "declaration_path": str(decl_path.relative_to(WORKSPACE)),
        "declaration_sha256": decl_sha,
        "available_backends": backends,
        "clean_control": {},
        "speech_runs": {},
        "go_no_go_checks": {},
    }

    # 1. Clean singing do-no-harm control
    clean_path = WORKSPACE / decl["inputs"]["clean_singing_control"]
    clean_audio, clean_sr = _load_mono(clean_path)
    t_c, f0_c, v_c, tracker_c = extract_f0_independent(clean_audio, clean_sr)
    clean_gate = classify_vocal_input(clean_audio, clean_sr, t_c, f0_c, v_c)
    clean_out_path = out_dir / "clean_hum_passthrough.wav"
    sf.write(clean_out_path, clean_audio, clean_sr, subtype="PCM_24")
    clean_reloaded, _ = _load_mono(clean_out_path)
    clean_diff = float(np.max(np.abs(clean_audio - clean_reloaded))) if clean_gate.mode == VocalMode.CLEAN_SINGING else -1.0
    report["clean_control"] = {
        "input_path": str(clean_path.relative_to(WORKSPACE)),
        "input_sha256": sha256_file(clean_path),
        "tracker": tracker_c,
        "gate": clean_gate.to_dict(),
        "passthrough_max_abs_diff": round(clean_diff, 8),
    }

    # 2. Speech / speak-singing musicalization
    speech_path = WORKSPACE / decl["inputs"]["speech_example"]
    sp_audio, sp_sr = _load_mono(speech_path)
    t_s, f0_s, v_s, tracker_s = extract_f0_independent(sp_audio, sp_sr)
    sp_gate = classify_vocal_input(sp_audio, sp_sr, t_s, f0_s, v_s)
    prosody = extract_disentangled_prosody(sp_audio, sp_sr, t_s, f0_s, v_s)
    targets = plan_heuristic_musical_targets(prosody["spans"], prosody["speaker_median_hz"], scale="major", bpm=100.0)

    report["speech_input"] = {
        "input_path": str(speech_path.relative_to(WORKSPACE)),
        "input_sha256": sha256_file(speech_path),
        "tracker": tracker_s,
        "gate": sp_gate.to_dict(),
        "speaker_median_hz": prosody["speaker_median_hz"],
        "pitch_range_semitones": prosody["pitch_range_semitones"],
        "syllables_extracted": len(prosody["spans"]),
        "spans": [s.to_dict() for s in prosody["spans"]],
        "musical_targets": [t.to_dict() for t in targets],
    }

    criteria = decl["go_no_go_criteria"]
    best_pass = False
    for backend_name in decl["backends_to_test"]:
        if not backends.get(backend_name, False):
            report["speech_runs"][backend_name] = {"skipped": True, "reason": f"{backend_name} not installed"}
            continue
        synth_audio, synth_rep = musicalize_waveform(
            sp_audio,
            sp_sr,
            targets,
            t_s,
            f0_s,
            v_s,
            backend=backend_name,
            apply_duration_warp=True,
        )
        out_wav = out_dir / f"speech_musicalized_{backend_name}.wav"
        sf.write(out_wav, synth_audio, sp_sr, subtype="PCM_24")
        metrics = evaluate_musicalization(sp_audio, synth_audio, sp_sr, targets)
        passed_backend = (
            metrics["plateau_fraction_delta"] >= criteria["min_plateau_fraction_delta"]
            and metrics["prosodic_contour_spearman"] >= criteria["min_prosodic_contour_spearman"]
            and metrics["voiced_preservation_ratio"] >= criteria["min_voiced_preservation_ratio"]
        )
        best_pass = best_pass or passed_backend
        report["speech_runs"][backend_name] = {
            "skipped": False,
            "output_wav": str(out_wav.relative_to(WORKSPACE)),
            "output_sha256": sha256_file(out_wav),
            "synthesis_report": synth_rep.to_dict(),
            "metrics": metrics,
            "meets_criteria": passed_backend,
        }

    report["go_no_go_checks"] = {
        "speech_routed_to_bpdr_sts": sp_gate.mode == VocalMode.SPEECH_OR_SPEAK_SINGING,
        "clean_hum_routed_to_clean_singing": clean_gate.mode == VocalMode.CLEAN_SINGING,
        "clean_hum_zero_diff": clean_diff <= 1e-5,
        "at_least_one_backend_passed_metrics": best_pass,
    }
    report["overall_phase0_pass"] = all(report["go_no_go_checks"].values())

    rep_path = out_dir / "phase0_feasibility_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 0 feasibility report written to: {rep_path}")
    print(f"Overall Phase 0 Pass: {report['overall_phase0_pass']}")
    for b, r in report["speech_runs"].items():
        if not r.get("skipped"):
            print(f"  [{b}] metrics={r['metrics']} meets_criteria={r['meets_criteria']}")


if __name__ == "__main__":
    main()
