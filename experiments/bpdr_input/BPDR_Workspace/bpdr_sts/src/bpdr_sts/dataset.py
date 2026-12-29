"""Paired Speech-to-Singing dataset discovery, singer-disjoint splitting, and alignment."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import MusicalTargetSpan, SyllableSpan, sha256_file
from .decomposition import extract_disentangled_prosody, extract_f0_independent


@dataclass
class PairedUtterance:
    """One paired (speech, singing) utterance from NHSS or NUS-48E."""

    corpus: str
    singer_id: str
    song_id: str
    speech_wav: str
    sing_wav: str
    speech_label: Optional[str] = None
    sing_label: Optional[str] = None
    split: str = "unassigned"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _find_matching_label(wav_path: Path) -> Optional[str]:
    for ext in (".TextGrid", ".textgrid", ".txt", ".lab"):
        cand = wav_path.with_suffix(ext)
        if cand.is_file():
            return str(cand)
    return None


def discover_nhss_pairs(root: Path) -> List[PairedUtterance]:
    """Discover paired spoken/sung WAVs under NHSS directory layouts."""
    root = Path(root)
    if not root.is_dir():
        return []

    pairs: List[PairedUtterance] = []
    # Standard NHSS: Data/<singer>/<song>/Read/*.wav and Sing/*.wav (or read/sing case-insensitive)
    wavs = sorted(root.rglob("*.wav"))
    grouped: Dict[Tuple[str, str], Dict[str, List[Path]]] = {}
    for w in wavs:
        parts_lower = [p.lower() for p in w.relative_to(root).parts]
        role = None
        if any(p in ("read", "speech", "spoken") for p in parts_lower):
            role = "speech"
        elif any(p in ("sing", "singing", "song") for p in parts_lower):
            role = "sing"
        if role is None:
            continue
        # Infer singer_id and song_id from parent folders
        rel_parts = w.relative_to(root).parts
        singer_id = rel_parts[1] if len(rel_parts) >= 4 and rel_parts[0].lower() == "data" else rel_parts[0]
        song_id = rel_parts[2] if len(rel_parts) >= 4 and rel_parts[0].lower() == "data" else (
            rel_parts[1] if len(rel_parts) >= 3 else w.stem
        )
        grouped.setdefault((singer_id, song_id), {"speech": [], "sing": []})[role].append(w)

    for (singer_id, song_id), buckets in sorted(grouped.items()):
        if not buckets["speech"] or not buckets["sing"]:
            continue
        sp_map = {p.stem.lower(): p for p in buckets["speech"]}
        sg_map = {p.stem.lower(): p for p in buckets["sing"]}
        common = sorted(set(sp_map) & set(sg_map))
        if common:
            for key in common:
                sp_w, sg_w = sp_map[key], sg_map[key]
                pairs.append(
                    PairedUtterance(
                        corpus="nhss",
                        singer_id=singer_id,
                        song_id=f"{song_id}_{key}",
                        speech_wav=str(sp_w),
                        sing_wav=str(sg_w),
                        speech_label=_find_matching_label(sp_w),
                        sing_label=_find_matching_label(sg_w),
                    )
                )
        elif len(buckets["speech"]) == 1 and len(buckets["sing"]) == 1:
            sp_w, sg_w = buckets["speech"][0], buckets["sing"][0]
            pairs.append(
                PairedUtterance(
                    corpus="nhss",
                    singer_id=singer_id,
                    song_id=song_id,
                    speech_wav=str(sp_w),
                    sing_wav=str(sg_w),
                    speech_label=_find_matching_label(sp_w),
                    sing_label=_find_matching_label(sg_w),
                )
            )
    return pairs


def discover_nus48e_pairs(root: Path) -> List[PairedUtterance]:
    """Discover paired <singer>/read/*.wav and <singer>/sing/*.wav in NUS-48E."""
    root = Path(root)
    if not root.is_dir():
        return []

    # Handle wrapper folder (e.g. nus48e/nus-smc-corpus_48/<singer>/read)
    scan_root = root
    nested = root / "nus-smc-corpus_48"
    if nested.is_dir():
        scan_root = nested

    pairs: List[PairedUtterance] = []
    for singer_dir in sorted([d for d in scan_root.iterdir() if d.is_dir()], key=lambda d: d.name):
        read_dir = next((d for d in singer_dir.iterdir() if d.is_dir() and d.name.lower() == "read"), None)
        sing_dir = next((d for d in singer_dir.iterdir() if d.is_dir() and d.name.lower() == "sing"), None)
        if read_dir is None or sing_dir is None:
            continue
        sp_map = {p.stem.lower(): p for p in sorted(read_dir.glob("*.wav"))}
        sg_map = {p.stem.lower(): p for p in sorted(sing_dir.glob("*.wav"))}
        for song_key in sorted(set(sp_map) & set(sg_map)):
            sp_w, sg_w = sp_map[song_key], sg_map[song_key]
            pairs.append(
                PairedUtterance(
                    corpus="nus48e",
                    singer_id=singer_dir.name,
                    song_id=song_key,
                    speech_wav=str(sp_w),
                    sing_wav=str(sg_w),
                    speech_label=_find_matching_label(sp_w),
                    sing_label=_find_matching_label(sg_w),
                )
            )
    return pairs


def assign_singer_splits(
    records: Sequence[PairedUtterance],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 339,
) -> List[PairedUtterance]:
    """Deterministically assign train/val/test splits strictly by singer_id (zero leakage)."""
    singers = sorted({r.singer_id for r in records})
    rng = random.Random(seed)
    rng.shuffle(singers)

    n = len(singers)
    if n < 3:
        split_map = {s: "train" for s in singers}
    else:
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_s = set(singers[:n_train])
        val_s = set(singers[n_train : n_train + n_val])
        test_s = set(singers[n_train + n_val :])
        assert train_s.isdisjoint(val_s) and train_s.isdisjoint(test_s) and val_s.isdisjoint(test_s)
        split_map = {s: ("train" if s in train_s else ("val" if s in val_s else "test")) for s in singers}

    out: List[PairedUtterance] = []
    for r in records:
        out.append(
            PairedUtterance(
                corpus=r.corpus,
                singer_id=r.singer_id,
                song_id=r.song_id,
                speech_wav=r.speech_wav,
                sing_wav=r.sing_wav,
                speech_label=r.speech_label,
                sing_label=r.sing_label,
                split=split_map[r.singer_id],
            )
        )
    return out


def _align_syllables_dtw(
    sp_spans: Sequence[SyllableSpan],
    sg_spans: Sequence[SyllableSpan],
    sp_dur: float,
    sg_dur: float,
) -> List[Tuple[int, int]]:
    """Monotonic DTW alignment between spoken and sung syllable spans (pos + relative pitch)."""
    n, m = len(sp_spans), len(sg_spans)
    if n == 0 or m == 0:
        return []

    dp = np.full((n + 1, m + 1), np.inf, dtype=float)
    back = np.zeros((n + 1, m + 1, 2), dtype=int)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        p_i = sp_spans[i - 1].peak_s / max(sp_dur, 1e-4)
        r_i = sp_spans[i - 1].rel_semitones
        for j in range(1, m + 1):
            p_j = sg_spans[j - 1].peak_s / max(sg_dur, 1e-4)
            r_j = sg_spans[j - 1].rel_semitones
            cost = abs(p_i - p_j) * 4.0 + abs(r_i - r_j) * 0.15
            choices = (
                (dp[i - 1, j - 1], (i - 1, j - 1)),
                (dp[i - 1, j] + 0.35, (i - 1, j)),
                (dp[i, j - 1] + 0.35, (i, j - 1)),
            )
            best_prev, prev_idx = min(choices, key=lambda c: c[0])
            dp[i, j] = cost + best_prev
            back[i, j] = prev_idx

    path: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        pi, pj = int(back[i, j, 0]), int(back[i, j, 1])
        if pi == i - 1 and pj == j - 1:
            path.append((i - 1, j - 1))
        i, j = pi, pj
    path.reverse()
    return path


def extract_paired_alignment_example(
    speech_audio: np.ndarray,
    sing_audio: np.ndarray,
    sr: int,
) -> Dict[str, Any]:
    """Extract disentangled speech (z_B, z_P) and paired singing (B_sing, P_sing) alignment."""
    t_sp, f0_sp, v_sp, tr_sp = extract_f0_independent(speech_audio, sr)
    t_sg, f0_sg, v_sg, tr_sg = extract_f0_independent(sing_audio, sr)

    sp_pros = extract_disentangled_prosody(speech_audio, sr, t_sp, f0_sp, v_sp)
    sg_pros = extract_disentangled_prosody(sing_audio, sr, t_sg, f0_sg, v_sg)

    sp_spans: List[SyllableSpan] = sp_pros["spans"]
    sg_spans: List[SyllableSpan] = sg_pros["spans"]

    sp_dur = len(speech_audio) / max(sr, 1)
    sg_dur = len(sing_audio) / max(sr, 1)
    aligned_idx = _align_syllables_dtw(sp_spans, sg_spans, sp_dur, sg_dur)

    pairs = []
    for i_sp, j_sg in aligned_idx:
        s_sp = sp_spans[i_sp]
        s_sg = sg_spans[j_sg]
        dur_ratio = float(np.clip(s_sg.duration_s / max(s_sp.duration_s, 0.04), 0.5, 3.0))
        pairs.append({
            "speech_span_id": s_sp.span_id,
            "sing_span_id": s_sg.span_id,
            "speech_rel_semitones": s_sp.rel_semitones,
            "sing_rel_semitones": s_sg.rel_semitones,
            "speech_duration_s": s_sp.duration_s,
            "sing_duration_s": s_sg.duration_s,
            "duration_ratio": round(dur_ratio, 4),
            "target_sing_f0_hz": s_sg.median_f0_hz,
        })

    return {
        "speech_tracker": tr_sp,
        "sing_tracker": tr_sg,
        "speech_speaker_median_hz": sp_pros["speaker_median_hz"],
        "sing_speaker_median_hz": sg_pros["speaker_median_hz"],
        "n_speech_spans": len(sp_spans),
        "n_sing_spans": len(sg_spans),
        "alignment_pairs": pairs,
    }


def build_corpus_manifest(records: Sequence[PairedUtterance], out_path: Path) -> Dict[str, Any]:
    """Build and write a SHA-256 provenanced corpus split manifest."""
    by_split: Dict[str, Dict[str, Any]] = {}
    for r in records:
        bucket = by_split.setdefault(r.split, {"n_utterances": 0, "singers": set()})
        bucket["n_utterances"] += 1
        bucket["singers"].add(r.singer_id)

    split_summary = {
        sp: {"n_utterances": b["n_utterances"], "n_singers": len(b["singers"]), "singers": sorted(b["singers"])}
        for sp, b in sorted(by_split.items())
    }

    manifest_items = []
    for r in records:
        d = r.to_dict()
        d["speech_wav_sha256"] = sha256_file(Path(r.speech_wav)) if Path(r.speech_wav).is_file() else None
        d["sing_wav_sha256"] = sha256_file(Path(r.sing_wav)) if Path(r.sing_wav).is_file() else None
        manifest_items.append(d)

    manifest = {
        "schema": "bpdr_sts_corpus_manifest/0.1",
        "total_pairs": len(records),
        "splits": split_summary,
        "records": manifest_items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
