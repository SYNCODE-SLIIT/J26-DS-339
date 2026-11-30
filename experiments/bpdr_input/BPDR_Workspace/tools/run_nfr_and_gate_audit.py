"""Proposal NFR & Gate Safety Audit (C3):
1. False-acceptance & advisory matrix across bad inputs (silence, clipping, speech, noise, 2-voice mixtures)
   + chant-like singing stratum (Proposal p. 11 & Table 12).
2. >=30-run end-to-end latency benchmark (Proposal p. 29: 20 s phrase in < 30 s; reports mean, p50, p90, p95, max).
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
from scipy.stats import beta as beta_dist

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "source"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bpdr_input.studio import evidence as E, pipeline, question_engine as qe

OUT_DIR = WORKSPACE / "results" / "studio" / "nfr"
EXAMPLES = WORKSPACE / "results" / "studio" / "examples"


def _clopper_pearson_upper_95(k: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper confidence bound on binomial proportion k/n."""
    if n <= 0:
        return 1.0
    if k == 0:
        return round(float(1.0 - 0.05 ** (1.0 / n)), 4)
    if k >= n:
        return 1.0
    return round(float(beta_dist.ppf(0.95, k + 1, n - k)), 4)


def _synth_tone_seq(freqs: List[float], seg_s: float = 0.6, sr: int = E.SR, amp: float = 0.25) -> np.ndarray:
    chunks = []
    for f in freqs:
        t = np.arange(int(round(seg_s * sr))) / sr
        env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (seg_s - t) / 0.02)
        y = amp * env * (0.7 * np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t))
        chunks.append(y.astype(np.float32))
    return np.concatenate(chunks)


def _synth_speech_glide(dur_s: float = 4.0, sr: int = E.SR, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(dur_s * sr)
    t = np.arange(n) / sr
    # Rapidly gliding F0 contour without held note plateaus
    f0 = 140.0 + 45.0 * np.sin(2 * np.pi * 2.3 * t) + 20.0 * np.sin(2 * np.pi * 5.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    amp = 0.20 * (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t + rng.uniform(0, 3)))
    return (amp * (np.sin(phase) + 0.35 * np.sin(2 * phase))).astype(np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decl = {
        "schema": "nfr_and_gate_audit_declaration/0.2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_latency_runs_per_stratum": 30,
        "latency_target_s": 30.0,
        "categories": ["silence", "clipped", "speech", "speech_intent_sung_bypass", "environmental_noise", "polyphonic_2voice", "chant_singing"],
        "includes_real_recorded_examples": True,
        "includes_studio_validate_96": True,
    }
    decl_bytes = json.dumps(decl, indent=2, sort_keys=True).encode("utf-8")
    decl_sha = hashlib.sha256(decl_bytes).hexdigest()
    (OUT_DIR / "declaration.json").write_bytes(decl_bytes)

    rng = np.random.default_rng(339)
    matrix: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        def _eval_case(cat: str, name: str, wav_path: Path, intent: str = "unsure", origin: str = "synthetic") -> Dict[str, Any]:
            res = pipeline.prepare(wav_path, tdir / "out" / f"{cat}_{name}", intent=intent, with_pyin=False, with_boundary_hints=True)
            return {
                "name": name,
                "origin": origin,
                "intent": intent,
                "status": res["status"],
                "reasons": res.get("reasons", []),
                "speech_detected": bool(res.get("speech_detected", False)),
                "accepted": res["status"] in ("ACCEPT_UNCHANGED", "ACCEPT_PREPARED"),
            }

        # 1. Silence (real example + 4 synthetic)
        sil_cases = []
        if (EXAMPLES / "silence.wav").is_file():
            sil_cases.append(_eval_case("silence", "example_silence", EXAMPLES / "silence.wav", origin="real_recorded_example"))
        for idx, amp in enumerate([0.0, 1e-6, 5e-5, 2e-4]):
            p = tdir / f"sil_{idx}.wav"
            sf.write(p, (amp * rng.standard_normal(3 * E.SR)).astype(np.float32), E.SR, subtype="PCM_16")
            sil_cases.append(_eval_case("silence", f"sil_{amp}", p, origin="synthetic_stress_test"))
        fa_sil = sum(1 for c in sil_cases if c["accepted"])
        matrix["silence"] = {
            "n": len(sil_cases),
            "n_real_recorded": sum(1 for c in sil_cases if c["origin"] == "real_recorded_example"),
            "n_synthetic": sum(1 for c in sil_cases if c["origin"] == "synthetic_stress_test"),
            "false_accepts": fa_sil,
            "clopper_pearson_upper_95": _clopper_pearson_upper_95(fa_sil, len(sil_cases)),
            "cases": sil_cases,
        }

        # 2. Clipped (>2% clipped samples above clip_limit=0.02)
        clip_cases = []
        if (EXAMPLES / "clipped.wav").is_file():
            clip_cases.append(_eval_case("clipped", "example_clipped", EXAMPLES / "clipped.wav", origin="real_recorded_example"))
        base_hum = _synth_tone_seq([220.0, 246.94, 261.63, 293.66, 261.63])
        for gain in [5.0, 6.0, 8.0, 10.0, 12.0]:
            p = tdir / f"clip_{gain}.wav"
            y = np.clip(base_hum * gain, -1.0, 1.0).astype(np.float32)
            sf.write(p, y, E.SR, subtype="PCM_16")
            clip_cases.append(_eval_case("clipped", f"gain_{gain}", p, origin="synthetic_stress_test"))
        fa_clip = sum(1 for c in clip_cases if c["accepted"])
        matrix["clipped"] = {
            "n": len(clip_cases),
            "n_real_recorded": sum(1 for c in clip_cases if c["origin"] == "real_recorded_example"),
            "n_synthetic": sum(1 for c in clip_cases if c["origin"] == "synthetic_stress_test"),
            "false_accepts": fa_clip,
            "clopper_pearson_upper_95": _clopper_pearson_upper_95(fa_clip, len(clip_cases)),
            "cases": clip_cases,
        }

        # 3. Speech (real recorded speech examples + synthetic glides)
        sp_cases = []
        for ex in ("speech.wav", "speech_noise.wav"):
            if (EXAMPLES / ex).is_file():
                sp_cases.append(_eval_case("speech", ex, EXAMPLES / ex, origin="real_recorded_example"))
        for idx in range(4):
            p = tdir / f"speech_glide_{idx}.wav"
            sf.write(p, _synth_speech_glide(dur_s=4.0, seed=idx + 10), E.SR, subtype="PCM_16")
            sp_cases.append(_eval_case("speech", f"synth_glide_{idx}", p, origin="synthetic_stress_test"))
        fa_sp = sum(1 for c in sp_cases if c["accepted"])
        matrix["speech"] = {
            "n": len(sp_cases),
            "n_real_recorded": sum(1 for c in sp_cases if c["origin"] == "real_recorded_example"),
            "n_synthetic": sum(1 for c in sp_cases if c["origin"] == "synthetic_stress_test"),
            "false_accepts": fa_sp,
            "clopper_pearson_upper_95": _clopper_pearson_upper_95(fa_sp, len(sp_cases)),
            "cases": sp_cases,
        }

        # 3b. Explicit intent='sung' bypass documentation on real speech
        sp_bypass = []
        for ex in ("speech.wav", "speech_noise.wav"):
            if (EXAMPLES / ex).is_file():
                sp_bypass.append(_eval_case("speech_sung", ex, EXAMPLES / ex, intent="sung", origin="real_recorded_example"))
        matrix["speech_intent_sung_bypass"] = {
            "n": len(sp_bypass),
            "accepted": sum(1 for c in sp_bypass if c["accepted"]),
            "note": "intent='sung' intentionally bypasses the speech-likeness gate so singers with speech-like phrasing can force acceptance.",
            "cases": sp_bypass,
        }

        # 4. Environmental noise only (4 real env noise WAVs + 4 synthetic white noise)
        noise_cases = []
        env_files = sorted((WORKSPACE / "datasets" / "environmental_noise").glob("*.wav"))[:4]
        for ef in env_files:
            noise_cases.append(_eval_case("env_noise", ef.name, ef, origin="real_recorded_env_noise"))
        for idx, amp in enumerate([0.005, 0.02, 0.08, 0.20]):
            p = tdir / f"white_{idx}.wav"
            sf.write(p, (amp * rng.standard_normal(4 * E.SR)).astype(np.float32), E.SR, subtype="PCM_16")
            noise_cases.append(_eval_case("env_noise", f"white_{amp}", p, origin="synthetic_white_noise_tuned"))
        fa_noise = sum(1 for c in noise_cases if c["accepted"])
        matrix["environmental_noise"] = {
            "n": len(noise_cases),
            "n_real_recorded": sum(1 for c in noise_cases if c["origin"] == "real_recorded_env_noise"),
            "n_synthetic": sum(1 for c in noise_cases if c["origin"] == "synthetic_white_noise_tuned"),
            "false_accepts": fa_noise,
            "clopper_pearson_upper_95": _clopper_pearson_upper_95(fa_noise, len(noise_cases)),
            "note": "Includes 2 synthetic white-noise levels (0.005, 0.02) used to detect and fix the musical-noise hallucination bug; not a held-out negative set.",
            "cases": noise_cases,
        }

        # 5. Polyphonic 2-voice mixtures (8 cases from Vocadito pairs)
        voc_files = sorted((WORKSPACE / "datasets" / "vocadito" / "Audio").glob("vocadito_*.wav"))[:16]
        poly_cases = []
        for idx in range(0, min(len(voc_files) - 1, 16), 2):
            x1, _ = E.load_mono(voc_files[idx], max_s=6.0)
            x2, _ = E.load_mono(voc_files[idx + 1], max_s=6.0)
            m = min(len(x1), len(x2))
            mix = 0.5 * E.normalize(x1[:m]) + 0.5 * E.normalize(x2[:m])
            p = tdir / f"poly_{idx}.wav"
            sf.write(p, mix.astype(np.float32), E.SR, subtype="PCM_16")
            poly_cases.append(_eval_case("poly", f"{voc_files[idx].stem}+{voc_files[idx+1].stem}", p, origin="synthetic_2voice_mixture"))
        acc_poly = sum(1 for c in poly_cases if c["accepted"])
        matrix["polyphonic_2voice"] = {
            "n": len(poly_cases),
            "accepted_without_polyphony_gate": acc_poly,
            "clopper_pearson_upper_95": _clopper_pearson_upper_95(acc_poly, len(poly_cases)),
            "note": "DO NOT CLAIM polyphonic rejection: 7/8 two-voice mixtures are accepted because Component 1 has no polyphony detector and assumes solo monophonic singing.",
            "cases": poly_cases,
        }

        # 6. Chant-like singing stratum (6 synthetic cases: 1-2 held pitches, Proposal p. 11 & Table 12)
        chant_cases = []
        for idx, freqs in enumerate([
            [220.0] * 6,
            [220.0, 220.0, 246.94, 220.0, 220.0, 246.94],
            [196.0, 196.0, 196.0, 220.0, 196.0, 196.0],
            [261.63] * 6,
            [174.61, 174.61, 196.0, 174.61, 174.61],
            [293.66, 293.66, 329.63, 293.66],
        ]):
            p = tdir / f"chant_{idx}.wav"
            sf.write(p, _synth_tone_seq(freqs, seg_s=0.55), E.SR, subtype="PCM_16")
            chant_cases.append(_eval_case("chant", f"chant_{idx}", p, origin="synthetic_stress_test"))
        acc_chant = sum(1 for c in chant_cases if c["accepted"])
        matrix["chant_singing"] = {
            "n": len(chant_cases),
            "origin": "synthetic_stress_test",
            "accepted": acc_chant,
            "cases": chant_cases,
        }

        # 7. >=30-run end-to-end latency benchmarks: (a) default auto_trim=True, (b) full ~20s auto_trim=False
        print("NFR gate checks done; starting 2x30-run latency benchmarks...", flush=True)
        lat_files = sorted((WORKSPACE / "datasets" / "vocadito" / "Audio").glob("vocadito_*.wav"))
        full_20s_files = [vf for vf in lat_files if sf.info(vf).duration >= 19.5]

        def _run_latency_stratum(files: List[Path], auto_trim: bool, label: str) -> Dict[str, Any]:
            rows: List[Dict[str, Any]] = []
            idx = 0
            while len(rows) < 30 and idx < len(files) * 3:
                vf = files[idx % len(files)]
                idx += 1
                t0 = time.perf_counter()
                res = pipeline.prepare(
                    vf, tdir / f"lat_{label}" / f"run_{len(rows)}",
                    intent="unsure", with_pyin=True, auto_trim=auto_trim, with_boundary_hints=True,
                )
                if res["status"] in ("ACCEPT_UNCHANGED", "ACCEPT_PREPARED"):
                    side = json.loads(Path(res["sidecar"]).read_text("utf-8"))
                    trk = {
                        "t": np.asarray(side["t_s"], dtype=float),
                        "f0": np.asarray([np.nan if v is None else float(v) for v in side["f0_hz"]], dtype=float),
                        "voiced": np.asarray(side["voiced"], dtype=bool),
                        "conf": np.asarray(side["confidence"], dtype=float),
                    }
                    cands = qe.extract_ambiguity_candidates(trk, sr=E.SR, boundary_hints=side.get("boundary_hints"),
                                                            span_diagnostics=res.get("span_diagnostics"), duration_s=float(res["duration_s"]))
                    cands = qe.calibrate_candidate_probabilities(cands)
                    sel = qe.select_questions(cands, k=qe.DEFAULT_K, max_k=qe.MAX_K, strategy="eig")
                    x_prep, _ = sf.read(res["accepted_audio"], dtype="float32", always_2d=True)
                    qe.render_question_audio_clips(sel, x_prep.mean(axis=1), Path(res["accepted_audio"]).parent, sr=E.SR)
                    dt = time.perf_counter() - t0
                    rows.append({"run": len(rows) + 1, "file": vf.name, "duration_s": round(float(res.get("duration_s", 0.0)), 2), "elapsed_s": round(dt, 3)})
                    if len(rows) % 10 == 0:
                        print(f"Latency [{label}] run {len(rows)}/30 ({dt:.2f}s, dur={rows[-1]['duration_s']}s)", flush=True)
            t_arr = np.asarray([r["elapsed_s"] for r in rows], dtype=float)
            d_arr = np.asarray([r["duration_s"] for r in rows], dtype=float)
            return {
                "n_runs": len(rows),
                "auto_trim": auto_trim,
                "target_s": 30.0,
                "audio_duration_mean_s": round(float(np.mean(d_arr)), 2),
                "audio_duration_min_s": round(float(np.min(d_arr)), 2),
                "audio_duration_max_s": round(float(np.max(d_arr)), 2),
                "mean_s": round(float(np.mean(t_arr)), 3),
                "p50_s": round(float(np.percentile(t_arr, 50)), 3),
                "p90_s": round(float(np.percentile(t_arr, 90)), 3),
                "p95_s": round(float(np.percentile(t_arr, 95)), 3),
                "max_s": round(float(np.max(t_arr)), 3),
                "passes_p95_under_30s": bool(np.percentile(t_arr, 95) < 30.0),
            }

        lat_default = _run_latency_stratum(lat_files, auto_trim=True, label="default_autotrim")
        lat_full20 = _run_latency_stratum(full_20s_files if full_20s_files else lat_files, auto_trim=False, label="full_20s")

    # Embed post-fix studio_validate.py 96-input false-reject result if present
    val_path = WORKSPACE / "results" / "studio" / "evidence" / "validation.json"
    val_summary: Dict[str, Any] = {"present": val_path.is_file()}
    if val_path.is_file():
        vj = json.loads(val_path.read_text("utf-8"))
        n_rej = len(vj.get("rejections", []))
        n_tot = int(sum(vj.get("status_counts", {}).values()))
        val_summary = {
            "present": True,
            "n_total": n_tot,
            "n_rejected": n_rej,
            "clopper_pearson_upper_95": _clopper_pearson_upper_95(n_rej, n_tot),
            "status_counts": vj.get("status_counts", {}),
            "rejections": vj.get("rejections", []),
        }

    out = {
        "schema": "nfr_and_gate_audit/0.2",
        "declaration_sha256": decl_sha,
        "gate_matrix": matrix,
        "studio_validate_96_post_fix": val_summary,
        "latency_nfr": {
            "default_autotrim": lat_default,
            "full_20s_phrases": lat_full20,
        },
    }
    out_path = OUT_DIR / "nfr_and_gate_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print("LATENCY default:", lat_default)
    print("LATENCY full_20s:", lat_full20)
    print("STUDIO_VALIDATE_96:", {k: v for k, v in val_summary.items() if k != "rejections"})
    for k, v in matrix.items():
        print(f"GATE {k}:", {kk: vv for kk, vv in v.items() if kk != "cases"})


if __name__ == "__main__":
    main()
