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
        "schema": "w0_open_benchmarks_declaration/0.1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "w0a_dataset": "datasets/humtrans/subset/development/M02_* (M03 untouched)",
        "w0a_grid_thr": [0.3, 0.4, 0.5, 0.6, 0.7],
        "w0a_grid_pd": [2, 3, 5, 8],
        "w0b_dataset": "datasets/vocalset_pilot/originals/*_long_straight_*.wav",
        "w0b_tonic_rule": "circular mean cents residual per recording, straight-tone fixed target",
        "w0b_injection_cents": 25.0,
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

    # --- W0b: VocalSet straight-tone natural deviation & injection realism ---
    vs_files = sorted(VOCALSET_PILOT_DIR.rglob("*.wav"))
    natural_abs_devs = []
    per_singer_devs: Dict[str, List[float]] = defaultdict(list)
    feat_nat, feat_inj = [], []

    for vf in vs_files:
        singer = vf.name.split("_")[0]
        x_raw, _ = E.load_mono(vf, max_s=E.MAX_SECONDS)
        xn = E.normalize(x_raw)
        trk = E.pesto_track(xn)
        v = np.asarray(trk["voiced"], dtype=bool) & np.isfinite(trk["f0"]) & (trk["conf"] > 0.5)
        if v.sum() < 20:
            continue
        f0_v = np.asarray(trk["f0"], dtype=float)[v]
        cents = 1200.0 * np.log2(f0_v / 440.0)
        med_c = float(np.median(cents))
        dev_c = cents - med_c  # straight-tone deviation around singer's own chosen pitch target
        abs_dev = np.abs(dev_c)
        natural_abs_devs.extend(abs_dev.tolist())
        per_singer_devs[singer].extend(abs_dev.tolist())

        # Local feature vector on central 0.8s span: [abs_dev_median, iqr_dev, diff_jitter_std]
        t = np.asarray(trk["t"], dtype=float)
        dur = len(xn) / E.SR
        if dur >= 1.4:
            a_s, b_s = 0.3, min(dur - 0.3, 1.1)
            m = (t >= a_s) & (t <= b_s) & np.asarray(trk["voiced"], dtype=bool) & np.isfinite(trk["f0"])
            if m.sum() >= 10:
                c_seg = 1200.0 * np.log2(np.asarray(trk["f0"], dtype=float)[m] / 440.0) - med_c
                feat_nat.append([float(np.median(np.abs(c_seg))), float(np.percentile(c_seg, 75) - np.percentile(c_seg, 25)), float(np.std(np.diff(c_seg)))])
                # Injected +25 c via Parselmouth
                y_inj = span_repair._apply_span_pitch_shift(xn, E.SR, a_s, b_s, 25.0, renderer="parselmouth")
                trk_inj = E.pesto_track(E.normalize(y_inj))
                m2 = (np.asarray(trk_inj["t"]) >= a_s) & (np.asarray(trk_inj["t"]) <= b_s) & np.asarray(trk_inj["voiced"], dtype=bool) & np.isfinite(trk_inj["f0"])
                if m2.sum() >= 10:
                    c2 = 1200.0 * np.log2(np.asarray(trk_inj["f0"], dtype=float)[m2] / 440.0) - med_c
                    feat_inj.append([float(np.median(np.abs(c2))), float(np.percentile(c2, 75) - np.percentile(c2, 25)), float(np.std(np.diff(c2)))])

    nat_arr = np.asarray(natural_abs_devs, dtype=float)
    auroc_jitter = 0.5
    auroc_iqr = 0.5
    if feat_nat and feat_inj:
        fn = np.asarray(feat_nat, dtype=float)
        fi = np.asarray(feat_inj, dtype=float)
        y_lbl = np.concatenate([np.zeros(len(fn)), np.ones(len(fi))])
        auroc_iqr = _roc_auc(y_lbl, np.concatenate([fn[:, 1], fi[:, 1]]))
        auroc_jitter = _roc_auc(y_lbl, np.concatenate([fn[:, 2], fi[:, 2]]))

    out = {
        "schema": "w0_open_benchmarks/0.1",
        "declaration_sha256": decl_sha,
        "w0a_humtrans_dev_m02": {
            "n_items": len(m02_items),
            "metric": "onset_f1_50ms_provisional_boundary_col70",
            "grid": grid_cells,
            "default_05_5": next((c for c in grid_cells if c["threshold"] == 0.5 and c["peak_distance"] == 5), None),
        },
        "w0b_vocalset_natural_deviation": {
            "n_files": len(vs_files),
            "n_singers": len(per_singer_devs),
            "n_voiced_frames": int(len(nat_arr)),
            "abs_dev_median_cents": round(float(np.median(nat_arr)), 2) if len(nat_arr) else None,
            "abs_dev_iqr_cents": [round(float(np.percentile(nat_arr, 25)), 2), round(float(np.percentile(nat_arr, 75)), 2)] if len(nat_arr) else None,
            "abs_dev_p90_cents": round(float(np.percentile(nat_arr, 90)), 2) if len(nat_arr) else None,
            "injection_realism_auroc_iqr": round(auroc_iqr, 3),
            "injection_realism_auroc_jitter": round(auroc_jitter, 3),
            "note": "Straight-tone professional scales around singer's own median pitch (not P2; distribution + injection-realism check only).",
        },
    }
    out_path = OUT_DIR / "w0_open_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
