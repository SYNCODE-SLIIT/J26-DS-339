"""Prepare singer-disjoint paired NHSS and NUS-48E manifests for BPDR-STS."""

import json
from pathlib import Path
import sys

BPDR_STS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BPDR_STS_ROOT / "src"))

from bpdr_sts.dataset import (
    PairedUtterance,
    assign_singer_splits,
    build_corpus_manifest,
    discover_nhss_pairs,
    discover_nus48e_pairs,
)


def main() -> None:
    datasets_root = BPDR_STS_ROOT / "datasets"
    nhss_dir = datasets_root / "nhss"
    nus_dir = datasets_root / "nus48e"
    out_dir = BPDR_STS_ROOT / "results" / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    nhss_raw = discover_nhss_pairs(nhss_dir)
    nus_raw = discover_nus48e_pairs(nus_dir)

    if nhss_raw:
        nhss_split = assign_singer_splits(nhss_raw, train_ratio=0.6, val_ratio=0.2, seed=339)
        # NUS-48E is strictly sealed for cross-dataset generalization when NHSS is present
        nus_sealed = [
            PairedUtterance(
                corpus=r.corpus,
                singer_id=r.singer_id,
                song_id=r.song_id,
                speech_wav=r.speech_wav,
                sing_wav=r.sing_wav,
                speech_label=r.speech_label,
                sing_label=r.sing_label,
                split="cross_dataset_test",
            )
            for r in nus_raw
        ]
        all_records = nhss_split + nus_sealed
        split_policy = "nhss_singer_disjoint_plus_sealed_nus48e"
    elif nus_raw:
        all_records = assign_singer_splits(nus_raw, train_ratio=0.6, val_ratio=0.2, seed=339)
        split_policy = "nus48e_only_singer_disjoint_pilot"
    else:
        all_records = []
        split_policy = "none"

    manifest_path = out_dir / "paired_corpora_manifest.json"
    if all_records:
        manifest = build_corpus_manifest(all_records, manifest_path)
        manifest["split_policy"] = split_policy
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Paired corpora manifest written to: {manifest_path}")
        print(f"Split policy: {split_policy}")
        print(f"Total pairs: {manifest['total_pairs']}, splits: {manifest['splits']}")
    else:
        status = {
            "schema": "bpdr_sts_corpus_status/0.1",
            "nhss_dir": str(nhss_dir),
            "nhss_pairs_found": 0,
            "nus48e_dir": str(nus_dir),
            "nus48e_pairs_found": 0,
            "instructions": "Place NHSS under bpdr_sts/datasets/nhss/ and NUS-48E under bpdr_sts/datasets/nus48e/ per bpdr_sts/DATASETS_ACQUISITION.md, then re-run this script.",
        }
        status_path = out_dir / "paired_corpora_status.json"
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"No paired NHSS/NUS-48E audio found yet. Status written to: {status_path}")


if __name__ == "__main__":
    main()
