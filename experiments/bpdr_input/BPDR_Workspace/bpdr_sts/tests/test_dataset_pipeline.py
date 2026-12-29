"""Tests for the Phase 1 paired NHSS/NUS-48E dataset discovery, splitting, and alignment pipeline."""

from pathlib import Path
import tempfile
import unittest
import numpy as np

from bpdr_sts.dataset import (
    PairedUtterance,
    assign_singer_splits,
    build_corpus_manifest,
    discover_nhss_pairs,
    discover_nus48e_pairs,
    extract_paired_alignment_example,
)


def _synth_gliding_speech(sr: int = 16000) -> np.ndarray:
    chunks = []
    for f_a, f_b, dur in [(170, 120, 0.22), (140, 210, 0.24), (200, 130, 0.22), (150, 225, 0.24)]:
        t = np.arange(int(sr * dur)) / sr
        f = np.linspace(f_a, f_b, len(t))
        env = np.sin(np.pi * t / dur)
        chunks.append((0.35 * env * np.sin(2.0 * np.pi * np.cumsum(f) / sr)).astype(np.float32))
        chunks.append(np.zeros(int(sr * 0.12), dtype=np.float32))
    return np.concatenate(chunks)


def _synth_steady_singing(sr: int = 16000) -> np.ndarray:
    chunks = []
    for freq, dur in [(164.81, 0.42), (196.0, 0.44), (174.61, 0.42), (220.0, 0.48)]:
        t = np.arange(int(sr * dur)) / sr
        env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (dur - t) / 0.03)
        chunks.append((0.35 * env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32))
        chunks.append(np.zeros(int(sr * 0.08), dtype=np.float32))
    return np.concatenate(chunks)


class TestDatasetPipeline(unittest.TestCase):
    def test_singer_disjoint_splits_have_zero_overlap(self):
        records = [
            PairedUtterance("nhss", f"S{s:02d}", f"song_{k}", f"sp_{s}_{k}.wav", f"sg_{s}_{k}.wav")
            for s in range(10)
            for k in range(3)
        ]
        split_a = assign_singer_splits(records, train_ratio=0.6, val_ratio=0.2, seed=339)
        split_b = assign_singer_splits(records, train_ratio=0.6, val_ratio=0.2, seed=339)
        self.assertEqual([r.split for r in split_a], [r.split for r in split_b])

        singers_by_split = {}
        for r in split_a:
            singers_by_split.setdefault(r.split, set()).add(r.singer_id)
        self.assertEqual(set(singers_by_split.keys()), {"train", "val", "test"})
        self.assertTrue(singers_by_split["train"].isdisjoint(singers_by_split["val"]))
        self.assertTrue(singers_by_split["train"].isdisjoint(singers_by_split["test"]))
        self.assertTrue(singers_by_split["val"].isdisjoint(singers_by_split["test"]))

    def test_discover_nhss_and_nus48e_directory_trees(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # NHSS layout
            nhss = root / "nhss"
            for singer in ("F01", "M01"):
                for song in ("S01", "S02"):
                    r_dir = nhss / "Data" / singer / song / "Read"
                    s_dir = nhss / "Data" / singer / song / "Sing"
                    r_dir.mkdir(parents=True, exist_ok=True)
                    s_dir.mkdir(parents=True, exist_ok=True)
                    (r_dir / "utt1.wav").write_bytes(b"RIFF")
                    (s_dir / "utt1.wav").write_bytes(b"RIFF")
                    (r_dir / "utt1.TextGrid").write_text("tg", encoding="utf-8")

            nhss_pairs = discover_nhss_pairs(nhss)
            self.assertEqual(len(nhss_pairs), 4)
            self.assertTrue(all(p.corpus == "nhss" for p in nhss_pairs))
            self.assertIsNotNone(nhss_pairs[0].speech_label)

            # NUS-48E layout
            nus = root / "nus48e"
            for singer in ("ADIZ", "MCUR"):
                (nus / singer / "read").mkdir(parents=True, exist_ok=True)
                (nus / singer / "sing").mkdir(parents=True, exist_ok=True)
                (nus / singer / "read" / "01.wav").write_bytes(b"RIFF")
                (nus / singer / "sing" / "01.wav").write_bytes(b"RIFF")
                (nus / singer / "sing" / "01.txt").write_text("lab", encoding="utf-8")

            nus_pairs = discover_nus48e_pairs(nus)
            self.assertEqual(len(nus_pairs), 2)
            self.assertTrue(all(p.corpus == "nus48e" for p in nus_pairs))

            manifest = build_corpus_manifest(nhss_pairs, root / "manifest.json")
            self.assertEqual(manifest["total_pairs"], 4)

    def test_extract_paired_alignment_example(self):
        sr = 16000
        sp = _synth_gliding_speech(sr)
        sg = _synth_steady_singing(sr)
        aligned = extract_paired_alignment_example(sp, sg, sr)
        self.assertGreaterEqual(aligned["n_speech_spans"], 3)
        self.assertGreaterEqual(aligned["n_sing_spans"], 3)
        self.assertGreaterEqual(len(aligned["alignment_pairs"]), 2)


if __name__ == "__main__":
    unittest.main()
