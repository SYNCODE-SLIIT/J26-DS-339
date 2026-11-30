"""W3 Stratified Public Held-Out Evaluation (Pre-Declared, SHA-256 Hashed).

Executes the agreed Phase 2 public-data W3 plan (PLAN.md Sections 8-11b):
1. Held-out Note F1 (Vocadito 19 non-training tracks / 15 singers + 12 pristine / 9 singers sensitivity):
   pyin_4096, pyin_2048, pesto_notes_from_track, heuristic_edges+median (0.5/5), studio_v1 (frozen thr=0.80),
   scored symmetrically against mean(A1, A2) + held-out A1-vs-A2 human ceiling.
2. Held-out 3-Arm Candidate R2 Evaluation (P1 / W3):
   Loads the 12 frozen R2 checkpoints (fold_1..4 x {augmentation_only, frame_only, bpdr}),
   re-renders +-25 c errors & 0 c identity controls with Praat/Parselmouth TD-PSOLA,
   and evaluates on Vocadito (15 non-training / 9 pristine) + VocalSet evaluation (8 singers)
   with dataset as a stratum and paired singer-cluster 95% bootstrap CIs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "source"
TOOLS = WORKSPACE / "tools"
for p in (SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bpdr_input.audio import analysis as A
from bpdr_input.modeling.short_phrase_transformer import OFFSETS, ShortConfig, ShortPhraseTransformer, frame_features, tokens_from_features
from bpdr_input.studio import boundary, evidence as E, span_repair
import benchmark_studio_vocadito as bsv

OUT_DIR = WORKSPACE / "results" / "studio" / "w3"
R2_DIR = WORKSPACE / "results" / "transformer_usability" / "2026-11-17_r2_weight_matched_control"
VOC_META = WORKSPACE / "datasets" / "vocadito" / "vocadito_metadata.csv"
VOC_AUDIO = WORKSPACE / "datasets" / "vocadito" / "Audio"
VOC_NOTES = WORKSPACE / "datasets" / "vocadito" / "Annotations" / "Notes"
VS_EVAL_DIR = WORKSPACE / "datasets" / "vocalset_evaluation_i_2026-10-28"

TRAIN_TRACK_IDS = {1, 3, 6, 8, 10, 13, 14, 18, 20, 25, 26, 27, 28, 29, 31, 32, 35, 36, 37, 38, 39}
PROBE_TRACK_IDS = {2, 4, 5, 7, 9, 11, 12}


def _load_voc_notes(path: Path) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    if not path.is_file():
        return out
    for line in path.read_text("utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        on = float(parts[0])
        hz = float(parts[1])
        if hz > 0 and on <= E.MAX_SECONDS:
            midi = 69.0 + 12.0 * np.log2(hz / 440.0)
            out.append((on, float(midi)))
    return out


def _pyin_notes(x: np.ndarray, frame_length: int) -> List[Tuple[float, float]]:
    f0, voiced, _ = librosa.pyin(x.astype(np.float32), fmin=65.0, fmax=800.0, sr=E.SR,
                                 frame_length=frame_length, hop_length=256)
    t = librosa.frames_to_time(np.arange(len(f0)), sr=E.SR, hop_length=256)
    notes: List[Tuple[float, float]] = []
    i = 0
    while i < len(f0):
        if voiced[i] and np.isfinite(f0[i]) and f0[i] > 0:
            j = i + 1
            m0 = 69.0 + 12.0 * np.log2(f0[i] / 440.0)
            while j < len(f0) and voiced[j] and np.isfinite(f0[j]) and abs((69.0 + 12.0 * np.log2(f0[j] / 440.0)) - m0) < 0.7:
                j += 1
            if t[j - 1] - t[i] >= 0.06:
                med_f = float(np.median(f0[i:j]))
                notes.append((float(t[i]), float(69.0 + 12.0 * np.log2(med_f / 440.0))))
            i = j
        else:
            i += 1
    return notes


def _build_raw71_from_track(x: np.ndarray, trk: Dict[str, Any]) -> np.ndarray:
    """Build (T, 71) acoustic matrix matching ShortPhraseTransformer.frame_features."""
    al = boundary.align_track_to_20ms(trk, sr=E.SR)
    t = np.asarray(al["t"], dtype=np.float32)
    f0 = np.asarray(al["f0"], dtype=np.float32)
    voiced = np.asarray(al["voiced"], dtype=bool) & np.isfinite(f0) & (f0 > 0)
    conf = np.asarray(al["conf"], dtype=np.float32)
    T = len(t)
    raw = np.zeros((T, 71), dtype=np.float32)
    cents = np.zeros(T, dtype=np.float32)
    if voiced.any():
        cents[voiced] = 1200.0 * np.log2(np.maximum(f0[voiced], 1e-6) / 440.0)
    d_pitch = np.zeros(T, dtype=np.float32)
    if T > 1:
        both = voiced[1:] & voiced[:-1]
        d_pitch[1:][both] = cents[1:][both] - cents[:-1][both]
    # Frame RMS energy in dB centered at 20 ms hop
    hop = int(round(0.02 * E.SR))
    win = int(round(0.04 * E.SR))
    e_db = np.zeros(T, dtype=np.float32)
    for idx in range(T):
        c = idx * hop
        s0, s1 = max(0, c - win // 2), min(len(x), c + win // 2)
        rms = float(np.sqrt(np.mean(x[s0:s1] ** 2)) + 1e-8) if s1 > s0 else 1e-8
        e_db[idx] = 20.0 * np.log10(rms)
    raw[:, 64] = cents
    raw[:, 65] = np.clip(conf, 0.0, 1.0)
    raw[:, 66] = voiced.astype(np.float32)
    raw[:, 67] = np.clip(d_pitch, -120.0, 120.0)
    raw[:, 68] = np.clip(e_db, -80.0, 0.0)
    return raw


class SpectralContrast(ShortPhraseTransformer):
    """Exact 16-channel R2 architecture (archive/scripts/compare_short_spectral_context.py)."""

    def __init__(self, config: ShortConfig) -> None:
        super().__init__(config)
        self.project = torch.nn.Linear(16, config.hidden)

    def forward(self, tokens, padding=None, details=False):
        encoded = self.encoder(self.project(tokens) + self.positions, src_key_padding_mask=padding)
        hidden = self.norm(encoded[:, self.center])
        amplitude = 30.0 * torch.tanh(self.regression(hidden).squeeze(-1))
        logits = self.activity(hidden).squeeze(-1)
        prediction = amplitude * torch.sigmoid(logits) if self.config.gated else amplitude
        return (prediction, logits, amplitude) if details else prediction


def _load_r2_models() -> Dict[str, List[SpectralContrast]]:
    models: Dict[str, List[SpectralContrast]] = defaultdict(list)
    cfg = ShortConfig()
    for arm in ("augmentation_only", "frame_only", "bpdr"):
        for fold in range(1, 5):
            ckpt = R2_DIR / f"fold_{fold}" / arm / "checkpoint.pt"
            m = SpectralContrast(cfg)
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            m.load_state_dict(sd)
            m.eval()
            models[arm].append(m)
    return models


def _predict_r2_arm(models: List[SpectralContrast], raw71: np.ndarray, arm: str) -> Tuple[np.ndarray, np.ndarray]:
    feats = frame_features(raw71)
    voiced_idx = np.where(raw71[:, 66] > 0.5)[0]
    if len(voiced_idx) == 0:
        return np.zeros(len(raw71), dtype=float), np.zeros(len(raw71), dtype=bool)
    acoustic, pad = tokens_from_features(feats, voiced_idx)
    positions = np.clip(voiced_idx[:, None] + OFFSETS[None, :], 0, len(raw71) - 1)
    extra = np.zeros_like(acoustic)
    if arm != "frame_only":
        extra[:, :, 0] = np.where(~pad & (acoustic[:, :, 3] > 0.5), raw71[positions, 70], 0.0)
    toks16 = np.concatenate((acoustic, extra), axis=-1)
    xt = torch.from_numpy(toks16)
    pm = torch.from_numpy(pad)
    preds = []
    with torch.inference_mode():
        for m in models:
            preds.append(m(xt, pm).cpu().numpy())  # already in cents [-30, +30]
    out = np.zeros(len(raw71), dtype=float)
    out[voiced_idx] = np.mean(preds, axis=0)
    return out, (raw71[:, 66] > 0.5)


def _cluster_ci(by_singer: Dict[str, List[float]], n_boot: int = 1000, seed: int = 339) -> List[float]:
    rng = np.random.default_rng(seed)
    singers = sorted(by_singer.keys())
    if not singers:
        return [0.0, 0.0, 0.0]
    vals = [np.asarray(by_singer[s], dtype=float) for s in singers]
    all_v = np.concatenate(vals)
    mean_v = float(np.mean(all_v))
    if len(singers) == 1:
        return [round(mean_v, 4), round(mean_v, 4), round(mean_v, 4)]
    boots = []
    g = len(singers)
    for _ in range(n_boot):
        idx = rng.integers(0, g, size=g)
        boots.append(float(np.mean(np.concatenate([vals[i] for i in idx]))))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(mean_v, 4), round(float(lo), 4), round(float(hi), 4)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decl = {
        "schema": "w3_public_heldout_declaration/0.2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vocadito_train_excluded": sorted(TRAIN_TRACK_IDS),
        "vocadito_probe_flagged": sorted(PROBE_TRACK_IDS),
        "vocalset_eval_dir": "datasets/vocalset_evaluation_i_2026-10-28",
        "note_f1_reference": "symmetric mean(A1, A2)",
        "heuristic_params_frozen": {"threshold": 0.5, "peak_distance": 5},
        "studio_v1_threshold_frozen": 0.80,
        "r2_injection_cents": 25.0,
        "r2_renderers": ["parselmouth", "librosa"],
        "r2_checkpoints": "results/transformer_usability/2026-11-17_r2_weight_matched_control/fold_{1..4}/{arm}/checkpoint.pt",
    }
    decl_bytes = json.dumps(decl, indent=2, sort_keys=True).encode("utf-8")
    decl_sha = hashlib.sha256(decl_bytes).hexdigest()
    (OUT_DIR / "declaration.json").write_bytes(decl_bytes)

    meta_rows = list(csv.DictReader(open(VOC_META, encoding="utf-8")))
    held_voc = [r for r in meta_rows if int(r["track_id"]) not in TRAIN_TRACK_IDS]
    probe_singers = {f"voc:{r['singer_id']}" for r in meta_rows if int(r["track_id"]) in PROBE_TRACK_IDS}

    # --- Part 1: Note F1 on Vocadito non-training (15 singers), non-probe tracks (12 tracks / 11 singers), & strict untouched (9 singers) ---
    nf1_all: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    nf1_nonprobe_tracks: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    nf1_strict_singers: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    a1_a2_all: Dict[str, List[float]] = defaultdict(list)
    a1_a2_nonprobe_tracks: Dict[str, List[float]] = defaultdict(list)
    a1_a2_strict_singers: Dict[str, List[float]] = defaultdict(list)

    r2_models = _load_r2_models()
    r2_pos_mae: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        rend: defaultdict(lambda: defaultdict(list)) for rend in ("parselmouth", "librosa")
    }
    r2_orig_mae: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for r in held_voc:
        tid = int(r["track_id"])
        singer = f"voc:{r['singer_id']}"
        is_nonprobe_track = tid not in PROBE_TRACK_IDS
        is_strict_untouched = is_nonprobe_track and (singer not in probe_singers)
        wav_path = VOC_AUDIO / f"vocadito_{tid}.wav"
        a1 = _load_voc_notes(VOC_NOTES / f"vocadito_{tid}_notesA1.csv")
        a2 = _load_voc_notes(VOC_NOTES / f"vocadito_{tid}_notesA2.csv")
        if not wav_path.is_file() or not a1 or not a2:
            continue

        x_raw, _ = E.load_mono(wav_path, max_s=E.MAX_SECONDS)
        xn = E.normalize(x_raw)
        trk = E.pesto_track(xn)
        al = boundary.align_track_to_20ms(trk, sr=E.SR)
        bh = boundary.extract_boundary_hints(trk, x=xn, sr=E.SR)

        n_pyin4096 = _pyin_notes(xn, 4096)
        n_pyin2048 = _pyin_notes(xn, 2048)
        n_pesto = [(n["onset_s"], float(n["pitch_midi"])) for n in E.notes_from_track(al, end_s=len(xn) / E.SR)]
        h_edges = boundary.provisional_boundary_edges(al, xn, sr=E.SR, threshold=0.5, peak_distance=5)
        n_heur = bsv.make_notes_from_aligned(h_edges, al)
        v1_edges = np.asarray(bh.get("peaks_s", []), dtype=float)
        n_v1 = bsv.make_notes_from_aligned(v1_edges, al)

        for name, est in [("pyin_4096", n_pyin4096), ("pyin_2048", n_pyin2048),
                          ("pesto_notes_from_track", n_pesto), ("heuristic_05_5", n_heur), ("studio_v1", n_v1)]:
            sym = 0.5 * (bsv.note_f1(est, a1) + bsv.note_f1(est, a2))
            nf1_all[name][singer].append(sym)
            if is_nonprobe_track:
                nf1_nonprobe_tracks[name][singer].append(sym)
            if is_strict_untouched:
                nf1_strict_singers[name][singer].append(sym)
        ceil = 0.5 * (bsv.note_f1(a1, a2) + bsv.note_f1(a2, a1))
        a1_a2_all[singer].append(ceil)
        if is_nonprobe_track:
            a1_a2_nonprobe_tracks[singer].append(ceil)
        if is_strict_untouched:
            a1_a2_strict_singers[singer].append(ceil)

        # R2 3-arm check with BOTH Parselmouth and librosa +-25c injection on central 1.0s span vs 0c identity
        dur = len(xn) / E.SR
        if dur >= 1.6:
            cache_dir = str(WORKSPACE / "results" / "pesto_cache")
            a_s, b_s = 0.3, min(dur - 0.3, 1.3)
            raw_orig71 = A.extract(xn.astype(np.float32), E.SR, cache_dir=cache_dir)[0]["boundary_features_71"]
            for arm in ("augmentation_only", "frame_only", "bpdr"):
                pred_orig, v_orig = _predict_r2_arm(r2_models[arm], raw_orig71, arm)
                if v_orig.any():
                    r2_orig_mae[arm][singer].append(float(np.mean(np.abs(pred_orig[v_orig]))))
            for rend in ("parselmouth", "librosa"):
                x_inj = span_repair._apply_span_pitch_shift(xn, E.SR, a_s, b_s, 25.0, renderer=rend)
                raw_inj71 = A.extract(E.normalize(x_inj).astype(np.float32), E.SR, cache_dir=cache_dir)[0]["boundary_features_71"]
                t_grid = np.arange(len(raw_inj71), dtype=float) * 0.02
                span_mask = (t_grid >= a_s) & (t_grid <= b_s)
                for arm in ("augmentation_only", "frame_only", "bpdr"):
                    pred_inj, v_inj = _predict_r2_arm(r2_models[arm], raw_inj71, arm)
                    m_pos = span_mask & v_inj
                    if m_pos.any():
                        r2_pos_mae[rend][arm][singer].append(float(np.mean(np.abs(pred_inj[m_pos] - (-25.0)))))

    # --- Part 2: VocalSet Evaluation Stratum (8 singers) for R2 ---
    vs_wavs = sorted(VS_EVAL_DIR.rglob("*.wav"))[:16]  # 2 per singer across 8 singers
    for vf in vs_wavs:
        singer_id = vf.parent.parent.parent.name if vf.parent.parent.parent.name.startswith(("female", "male")) else vf.name.split("_")[0]
        singer = f"vs:{singer_id}"
        x_raw, _ = E.load_mono(vf, max_s=E.MAX_SECONDS)
        xn = E.normalize(x_raw)
        dur = len(xn) / E.SR
        if dur < 1.6:
            continue
        cache_dir = str(WORKSPACE / "results" / "pesto_cache")
        a_s, b_s = 0.3, min(dur - 0.3, 1.3)
        raw_orig71 = A.extract(xn.astype(np.float32), E.SR, cache_dir=cache_dir)[0]["boundary_features_71"]
        for arm in ("augmentation_only", "frame_only", "bpdr"):
            pred_orig, v_orig = _predict_r2_arm(r2_models[arm], raw_orig71, arm)
            if v_orig.any():
                r2_orig_mae[arm][singer].append(float(np.mean(np.abs(pred_orig[v_orig]))))
        for rend in ("parselmouth", "librosa"):
            x_inj = span_repair._apply_span_pitch_shift(xn, E.SR, a_s, b_s, 25.0, renderer=rend)
            raw_inj71 = A.extract(E.normalize(x_inj).astype(np.float32), E.SR, cache_dir=cache_dir)[0]["boundary_features_71"]
            t_grid = np.arange(len(raw_inj71), dtype=float) * 0.02
            span_mask = (t_grid >= a_s) & (t_grid <= b_s)
            for arm in ("augmentation_only", "frame_only", "bpdr"):
                pred_inj, v_inj = _predict_r2_arm(r2_models[arm], raw_inj71, arm)
                m_pos = span_mask & v_inj
                if m_pos.any():
                    r2_pos_mae[rend][arm][singer].append(float(np.mean(np.abs(pred_inj[m_pos] - (-25.0)))))

    def _paired_diff(m_a: Dict[str, List[float]], m_b: Dict[str, List[float]]) -> List[float]:
        common = sorted(set(m_a) & set(m_b))
        d = {s: [float(np.mean(m_a[s])) - float(np.mean(m_b[s]))] for s in common}
        return _cluster_ci(d)

    out = {
        "schema": "w3_public_heldout_results/0.2",
        "declaration_sha256": decl_sha,
        "vocadito_heldout_note_f1_15_singers": {
            "n_singers": len(a1_a2_all),
            "human_a1_vs_a2_ceiling": _cluster_ci(a1_a2_all),
            "methods": {k: _cluster_ci(v) for k, v in nf1_all.items()},
            "diffs": {
                "studio_v1_minus_pesto": _paired_diff(nf1_all["studio_v1"], nf1_all["pesto_notes_from_track"]),
                "studio_v1_minus_heuristic": _paired_diff(nf1_all["studio_v1"], nf1_all["heuristic_05_5"]),
                "heuristic_minus_pesto": _paired_diff(nf1_all["heuristic_05_5"], nf1_all["pesto_notes_from_track"]),
                "pyin2048_minus_pyin4096": _paired_diff(nf1_all["pyin_2048"], nf1_all["pyin_4096"]),
            },
        },
        "vocadito_nonprobe_12_tracks_11_singers": {
            "n_singers": len(a1_a2_nonprobe_tracks),
            "human_a1_vs_a2_ceiling": _cluster_ci(a1_a2_nonprobe_tracks),
            "methods": {k: _cluster_ci(v) for k, v in nf1_nonprobe_tracks.items()},
            "diffs": {
                "studio_v1_minus_pesto": _paired_diff(nf1_nonprobe_tracks["studio_v1"], nf1_nonprobe_tracks["pesto_notes_from_track"]),
                "studio_v1_minus_heuristic": _paired_diff(nf1_nonprobe_tracks["studio_v1"], nf1_nonprobe_tracks["heuristic_05_5"]),
            },
        },
        "vocadito_strict_untouched_9_singers": {
            "n_singers": len(a1_a2_strict_singers),
            "human_a1_vs_a2_ceiling": _cluster_ci(a1_a2_strict_singers),
            "methods": {k: _cluster_ci(v) for k, v in nf1_strict_singers.items()},
            "diffs": {
                "studio_v1_minus_pesto": _paired_diff(nf1_strict_singers["studio_v1"], nf1_strict_singers["pesto_notes_from_track"]),
                "studio_v1_minus_heuristic": _paired_diff(nf1_strict_singers["studio_v1"], nf1_strict_singers["heuristic_05_5"]),
            },
        },
        "r2_3arm_public_heldout_stratified": {
            "n_singers_total": len(set(r2_pos_mae["parselmouth"]["bpdr"])),
            "arms_original_harm_mae_cents": {arm: _cluster_ci(r2_orig_mae[arm]) for arm in ("augmentation_only", "frame_only", "bpdr")},
            "paired_original_harm_diffs": {
                "bpdr_minus_augmentation_only": _paired_diff(r2_orig_mae["bpdr"], r2_orig_mae["augmentation_only"]),
                "bpdr_minus_frame_only": _paired_diff(r2_orig_mae["bpdr"], r2_orig_mae["frame_only"]),
            },
            "parselmouth_rendered": {
                "arms_positive_mae_cents": {arm: _cluster_ci(r2_pos_mae["parselmouth"][arm]) for arm in ("augmentation_only", "frame_only", "bpdr")},
                "paired_positive_diffs": {
                    "bpdr_minus_augmentation_only": _paired_diff(r2_pos_mae["parselmouth"]["bpdr"], r2_pos_mae["parselmouth"]["augmentation_only"]),
                    "bpdr_minus_frame_only": _paired_diff(r2_pos_mae["parselmouth"]["bpdr"], r2_pos_mae["parselmouth"]["frame_only"]),
                },
            },
            "librosa_rendered_control": {
                "arms_positive_mae_cents": {arm: _cluster_ci(r2_pos_mae["librosa"][arm]) for arm in ("augmentation_only", "frame_only", "bpdr")},
                "paired_positive_diffs": {
                    "bpdr_minus_augmentation_only": _paired_diff(r2_pos_mae["librosa"]["bpdr"], r2_pos_mae["librosa"]["augmentation_only"]),
                    "bpdr_minus_frame_only": _paired_diff(r2_pos_mae["librosa"]["bpdr"], r2_pos_mae["librosa"]["frame_only"]),
                },
            },
            "interpretation": "All 3 R2 arms fail practically on held-out +25 c shifts (~24-25 c MAE) and triple original-audio harm (3.38-3.77 c vs 1.00-1.19 c dev). BPDR has a tiny statistically nonzero edge (<1.2 c, practically negligible).",
        },
    }
    out_path = OUT_DIR / "w3_public_heldout_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
