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

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "source"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bpdr_input.studio import evidence as E, pipeline, question_engine as qe

OUT_DIR = WORKSPACE / "results" / "studio" / "nfr"
EXAMPLES = WORKSPACE / "web" / "examples"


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
        "schema": "nfr_and_gate_audit_declaration/0.1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_latency_runs": 30,
        "latency_target_s": 30.0,
        "categories": ["silence", "clipped", "speech", "environmental_noise", "polyphonic_2voice", "chant_singing"],
    }
    decl_bytes = json.dumps(decl, indent=2, sort_keys=True).encode("utf-8")
    decl_sha = hashlib.sha256(decl_bytes).hexdigest()
    (OUT_DIR / "declaration.json").write_bytes(decl_bytes)

    rng = np.random.default_rng(339)
    matrix: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        def _eval_case(cat: str, name: str, wav_path: Path, intent: str = "unsure") -> Dict[str, Any]:
            res = pipeline.prepare(wav_path, tdir / "out" / f"{cat}_{name}", intent=intent, with_pyin=False, with_boundary_hints=True)
            return {
                "name": name,
                "status": res["status"],
                "reasons": res.get("reasons", []),
                "speech_detected": bool(res.get("speech_detected", False)),
                "accepted": res["status"] in ("ACCEPT_UNCHANGED", "ACCEPT_PREPARED"),
            }

        # 1. Silence (5 cases)
        sil_cases = []
        for idx, amp in enumerate([0.0, 1e-6, 5e-5, 2e-4]):
            p = tdir / f"sil_{idx}.wav"
            sf.write(p, (amp * rng.standard_normal(3 * E.SR)).astype(np.float32), E.SR, subtype="PCM_16")
            sil_cases.append(_eval_case("silence", f"sil_{amp}", p))
        if (EXAMPLES / "silence.wav").is_file():
            sil_cases.append(_eval_case("silence", "example_silence", EXAMPLES / "silence.wav"))
        matrix["silence"] = {
            "n": len(sil_cases),
            "false_accepts": sum(1 for c in sil_cases if c["accepted"]),
            "cases": sil_cases,
        }

        # 2. Clipped (>2% clipped samples above clip_limit=0.02)
        clip_cases = []
        if (EXAMPLES / "clipped.wav").is_file():
            clip_cases.append(_eval_case("clipped", "example_clipped", EXAMPLES / "clipped.wav"))
        base_hum = _synth_tone_seq([220.0, 246.94, 261.63, 293.66, 261.63])
        for gain in [5.0, 6.0, 8.0, 10.0, 12.0]:
            p = tdir / f"clip_{gain}.wav"
            y = np.clip(base_hum * gain, -1.0, 1.0).astype(np.float32)
            sf.write(p, y, E.SR, subtype="PCM_16")
            clip_cases.append(_eval_case("clipped", f"gain_{gain}", p))
        matrix["clipped"] = {
            "n": len(clip_cases),
            "false_accepts": sum(1 for c in clip_cases if c["accepted"]),
            "cases": clip_cases,
        }

        # 3. Speech (6 cases)
        sp_cases = []
        for ex in ("speech.wav", "speech_noise.wav"):
            if (EXAMPLES / ex).is_file():
                sp_cases.append(_eval_case("speech", ex, EXAMPLES / ex))
        for idx in range(4):
            p = tdir / f"speech_glide_{idx}.wav"
            sf.write(p, _synth_speech_glide(dur_s=4.0, seed=idx + 10), E.SR, subtype="PCM_16")
            sp_cases.append(_eval_case("speech", f"synth_glide_{idx}", p))
        matrix["speech"] = {
            "n": len(sp_cases),
            "false_accepts": sum(1 for c in sp_cases if c["accepted"]),
            "cases": sp_cases,
        }

        # 4. Environmental noise only (8 cases)
        noise_cases = []
        env_files = sorted((WORKSPACE / "datasets" / "environmental_noise").glob("*.wav"))[:4]
        for ef in env_files:
            noise_cases.append(_eval_case("env_noise", ef.name, ef))
        for idx, amp in enumerate([0.005, 0.02, 0.08, 0.20]):
            p = tdir / f"white_{idx}.wav"
            sf.write(p, (amp * rng.standard_normal(4 * E.SR)).astype(np.float32), E.SR, subtype="PCM_16")
            noise_cases.append(_eval_case("env_noise", f"white_{amp}", p))
        matrix["environmental_noise"] = {
            "n": len(noise_cases),
            "false_accepts": sum(1 for c in noise_cases if c["accepted"]),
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
            poly_cases.append(_eval_case("poly", f"{voc_files[idx].stem}+{voc_files[idx+1].stem}", p))
        matrix["polyphonic_2voice"] = {
            "n": len(poly_cases),
            "accepted_without_polyphony_gate": sum(1 for c in poly_cases if c["accepted"]),
            "note": "Component 1 is a single-voice solo pipeline; 2-voice acceptance measures current lack of a dedicated polyphony detector.",
            "cases": poly_cases,
        }

        # 6. Chant-like singing stratum (6 cases: 1-2 held pitches, Proposal p. 11 & Table 12)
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
            chant_cases.append(_eval_case("chant", f"chant_{idx}", p))
        matrix["chant_singing"] = {
            "n": len(chant_cases),
            "accepted": sum(1 for c in chant_cases if c["accepted"]),
            "cases": chant_cases,
        }

        # 7. >=30-run end-to-end latency benchmark on ~18-20 s real Vocadito recordings
        print("NFR gate checks done; starting 30-run latency benchmark...", flush=True)
        lat_files = sorted((WORKSPACE / "datasets" / "vocadito" / "Audio").glob("vocadito_*.wav"))
        lat_rows: List[Dict[str, Any]] = []
        run_idx = 0
        while len(lat_rows) < 30 and run_idx < 60:
            vf = lat_files[run_idx % len(lat_files)]
            run_idx += 1
            t0 = time.perf_counter()
            res = pipeline.prepare(
                vf, tdir / "lat" / f"run_{len(lat_rows)}",
                intent="unsure", with_pyin=True, auto_trim=True, with_boundary_hints=True,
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
                lat_rows.append({"run": len(lat_rows) + 1, "file": vf.name, "duration_s": round(float(res.get("duration_s", 0.0)), 2), "elapsed_s": round(dt, 3)})
                if len(lat_rows) % 10 == 0:
                    print(f"Latency run {len(lat_rows)}/30 ({dt:.2f}s)", flush=True)

    times = np.asarray([r["elapsed_s"] for r in lat_rows], dtype=float)
    latency_summary = {
        "n_runs": len(lat_rows),
        "target_s": 30.0,
        "mean_s": round(float(np.mean(times)), 3),
        "p50_s": round(float(np.percentile(times, 50)), 3),
        "p90_s": round(float(np.percentile(times, 90)), 3),
        "p95_s": round(float(np.percentile(times, 95)), 3),
        "max_s": round(float(np.max(times)), 3),
        "passes_p95_under_30s": bool(np.percentile(times, 95) < 30.0),
    }

    out = {
        "schema": "nfr_and_gate_audit/0.1",
        "declaration_sha256": decl_sha,
        "gate_matrix": matrix,
        "latency_nfr": latency_summary,
    }
    out_path = OUT_DIR / "nfr_and_gate_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print("LATENCY:", latency_summary)
    for k, v in matrix.items():
        print(f"GATE {k}:", {kk: vv for kk, vv in v.items() if kk != "cases"})


if __name__ == "__main__":
    main()
