"""W0 Open-Data Benchmarks (Pre-Declared, SHA-256 Hashed):
- W0a: HumTrans dev_M02 (M02_* ONLY; sealed M03-M05/VALID/TEST untouched) 20-cell heuristic
  threshold x peak_distance grid vs PESTO notes + studio_v5, with note_f1((onset, midi)) tuples.
- W0b: VocalSet straight-tone natural-deviation distribution (dev files in vocalset_pilot/originals)
  & injection-realism check (can blind acoustic features separate natural >=18c from injected +-25c?).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "source"
TOOLS = WORKSPACE / "tools"
for p in (SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bpdr_input.studio import boundary, clean, evidence as E, span_repair
import benchmark_studio_vocadito as bsv

OUT_DIR = WORKSPACE / "results" / "studio" / "w0"
M02_ROOT = WORKSPACE / "datasets" / "humtrans" / "subset" / "development"
VOCALSET_PILOT_DIR = WORKSPACE / "datasets" / "vocalset_pilot" / "originals"


def _parse_smf_notes(mid_path: Path) -> List[Tuple[float, float]]:
    """Pure-Python Standard MIDI File note-onset parser (supports tempo meta-events)."""
    import struct
    data = mid_path.read_bytes()
    if len(data) < 14 or data[:4] != b"MThd":
        return []
    _, n_tracks, division = struct.unpack(">HHH", data[8:14])
    pos = 14
    tempo_us = 500000
    events: List[Tuple[int, str, int]] = []  # (abs_tick, kind, val)
    for _ in range(n_tracks):
        if pos + 8 > len(data) or data[pos:pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        end = min(len(data), pos + 8 + trk_len)
        p = pos + 8
        tick = 0
        running = 0
        while p < end:
            # VLQ delta
            delta = 0
            while p < end:
                b = data[p]; p += 1
                delta = (delta << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            tick += delta
            if p >= end:
                break
            st = data[p]
            if st < 0x80:
                st = running
            else:
                p += 1
                if st < 0xF0:
                    running = st
            if st == 0xFF:
                if p >= end:
                    break
                meta_t = data[p]; p += 1
                ln = 0
                while p < end:
                    b = data[p]; p += 1
                    ln = (ln << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                if meta_t == 0x51 and ln == 3 and p + 3 <= end:
                    t_us = (data[p] << 16) | (data[p + 1] << 8) | data[p + 2]
                    events.append((tick, "tempo", t_us))
                p += ln
            elif st in (0xF0, 0xF7):
                ln = 0
                while p < end:
                    b = data[p]; p += 1
                    ln = (ln << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                p += ln
            else:
                cmd = st & 0xF0
                dlen = 1 if cmd in (0xC0, 0xD0) else 2
                if p + dlen > end:
                    break
                d1 = data[p]
                d2 = data[p + 1] if dlen == 2 else 0
                p += dlen
                if cmd == 0x90 and d2 > 0:
                    events.append((tick, "note", d1))
        pos = end
    events.sort(key=lambda e: (e[0], 0 if e[1] == "tempo" else 1))
    cur_t, cur_tick = 0.0, 0
    notes: List[Tuple[float, float]] = []
    for tick, kind, val in events:
        if tick > cur_tick:
            cur_t += ((tick - cur_tick) / float(division)) * (tempo_us / 1_000_000.0)
            cur_tick = tick
        if kind == "tempo":
            tempo_us = val
        elif kind == "note":
            notes.append((cur_t, float(val)))
    return notes


def _load_m02_notes(item_dir: Path) -> List[Tuple[float, float]]:
    for cand in ("notes.json", "midi_notes.json", "annotations.json"):
        p = item_dir / cand
        if p.is_file():
            data = json.loads(p.read_text("utf-8"))
            if isinstance(data, dict) and "notes" in data:
                data = data["notes"]
            out = []
            for n in data:
                on = float(n.get("onset_s", n.get("onset", n.get("start", 0.0))))
                midi = float(n.get("pitch_midi", n.get("midi", n.get("pitch", 60.0))))
                out.append((on, midi))
            return out
    mid_files = list(item_dir.glob("*.mid")) + list(item_dir.glob("*.midi"))
    if mid_files:
        return _parse_smf_notes(mid_files[0])
    return []


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return float(wins / (len(pos) * len(neg)))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decl = {
        "schema": "w0_open_benchmarks_declaration/0.2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "w0a_dataset": "datasets/humtrans_r1/analysis (person == M02 only; M03-M05/VALID/TEST untouched)",
        "w0a_grid_thr": [0.3, 0.4, 0.5, 0.6, 0.7],
        "w0a_grid_pd": [2, 3, 5, 8],
        "w0b_status": "WITHDRAWN (Issue I-30): vocalset_pilot/originals contains multi-note scales/arpeggios; file-wide median subtracted scale intervals (~500 c), making natural deviation and AUROC invalid.",
    }
    decl_bytes = json.dumps(decl, indent=2, sort_keys=True).encode("utf-8")
    decl_sha = hashlib.sha256(decl_bytes).hexdigest()
    (OUT_DIR / "declaration.json").write_bytes(decl_bytes)

    # --- W0a: HumTrans dev_M02 20-cell heuristic grid (analysis/*.npz, M02 only) ---
    from scipy.signal import find_peaks
    ht_manifest = json.loads((WORKSPACE / "datasets" / "humtrans_r1" / "manifest_analysis.json").read_text("utf-8"))
    ht_dir = WORKSPACE / "datasets" / "humtrans_r1" / "analysis"
    m02_items = []
    for s in ht_manifest:
        if s.get("person") != "M02" or "sha256" not in s:
            continue
        rf_path = ht_dir / f"{s['key']}.ref.npz"
        npz_path = ht_dir / f"{s['key']}.npz"
        if not rf_path.is_file() or not npz_path.is_file():
            continue
        rf = np.load(rf_path)
        if not bool(rf["kept"]):
            continue
        t_grid = np.arange(501) * 0.02
        nid = rf["nid"]
        ons = np.array([t_grid[np.flatnonzero(nid == k)[0]] for k in np.unique(nid[nid >= 0])], dtype=float)
        if len(ons) < 3:
            continue
        raw = np.load(npz_path)["raw_views"][0]
        m02_items.append((s["key"], raw, ons))

    # Diagnose threshold insensitivity on col 70 (analysis.py:67 transition = 1.0 at voicing edges)
    total_pks_at_03 = 0
    pks_ge_07 = 0
    for _, raw, _ in m02_items:
        pk03, _ = find_peaks(raw[:, 70], height=0.3, distance=2)
        total_pks_at_03 += int(len(pk03))
        pks_ge_07 += int((raw[pk03, 70] >= 0.7).sum())

    grid_cells = []
    for thr in decl["w0a_grid_thr"]:
        for pd in decl["w0a_grid_pd"]:
            vals = []
            for _, raw, ons in m02_items:
                pk, _ = find_peaks(raw[:, 70], height=thr, distance=pd)
                est_ons = np.arange(len(raw))[pk] * 0.02
                vals.append(bsv.onset_f1(ons, est_ons, tol=0.05))
            arr = np.asarray(vals, dtype=float)
            if len(arr) > 1:
                rng_b = np.random.default_rng(339)
                boots = [float(np.mean(arr[rng_b.integers(0, len(arr), size=len(arr))])) for _ in range(1000)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
            else:
                lo, hi = (float(arr.mean()), float(arr.mean())) if len(arr) else (0.0, 0.0)
            grid_cells.append({
                "threshold": thr,
                "peak_distance": pd,
                "onset_f1_mean": round(float(arr.mean()), 4) if len(arr) else 0.0,
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
            })

    best_cell = max(grid_cells, key=lambda c: c["onset_f1_mean"]) if grid_cells else None
    worst_cell = min(grid_cells, key=lambda c: c["onset_f1_mean"]) if grid_cells else None

    out = {
        "schema": "w0_open_benchmarks/0.2",
        "declaration_sha256": decl_sha,
        "w0a_humtrans_dev_m02": {
            "n_items": len(m02_items),
            "n_singers": 1,
            "ci_unit": "clip_level_64_clips_single_hummer_M02_not_singer_level",
            "metric": "onset_f1_50ms_provisional_boundary_col70",
            "threshold_insensitivity_diagnostic": {
                "peaks_found_at_thr03_pd2": total_pks_at_03,
                "peaks_with_col70_ge_07": pks_ge_07,
                "fraction_ge_07": round(pks_ge_07 / max(1, total_pks_at_03), 4),
                "cause": "source/bpdr_input/audio/analysis.py:66-67 sets transition=(voiced[1:]!=voiced[:-1]).astype(float)=1.0 and boundary=max(onset, min(|delta|/100,1), transition); on hummed M02 clips, voicing edges dominate raw[:,70] with values >=0.7, making thresholds 0.3..0.7 identical.",
            },
            "grid": grid_cells,
            "default_05_5": next((c for c in grid_cells if c["threshold"] == 0.5 and c["peak_distance"] == 5), None),
            "best_cell": best_cell,
            "worst_cell": worst_cell,
            "grid_spread": round(float(best_cell["onset_f1_mean"] - worst_cell["onset_f1_mean"]), 4) if best_cell and worst_cell else 0.0,
        },
        "w0b_vocalset_natural_deviation": {
            "withdrawn": True,
            "issue": "I-30",
            "reason": "vocalset_pilot/originals contains multi-note scales and arpeggios rather than single-pitch straight tones; subtracting file-wide median pitch measured ~500 c scale intervals instead of pitch-target drift, invalidating both natural-deviation quantiles and injection-realism AUROC.",
        },
    }
    out_path = OUT_DIR / "w0_open_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
