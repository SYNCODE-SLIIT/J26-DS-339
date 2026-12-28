"""Chord-label parsing and pitch-class content shared by all three datasets."""
import numpy as np

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FAMILY_OF = {
    "maj": 0, "maj7": 0, "maj6": 0, "maj9": 0,
    "min": 1, "min7": 1, "min6": 1, "min9": 1, "minmaj7": 1,
    "7": 2, "9": 2, "dim": 3, "dim7": 3, "hdim7": 4, "aug": 5,
    "sus2": 6, "sus4": 6, "sus4(b7)": 6,
}
FAMILY_PCS = [(0, 4, 7), (0, 3, 7), (0, 4, 7, 10), (0, 3, 6), (0, 3, 6, 10), (0, 4, 8), (0, 5, 7)]

CHORD_TONES = np.zeros((84, 12), dtype=np.float32)
for _r in range(12):
    for _f, _p in enumerate(FAMILY_PCS):
        for _i in _p:
            CHORD_TONES[_r * 7 + _f, (_r + _i) % 12] = 1

# Provisional function map in the relative-major frame, as in Phase 3: 0 T, 1 PD, 2 D, -1 unmapped.
FUNCTION = np.full(84, -1)
for _r, _f, _v in [(0, 0, 0), (9, 1, 0), (2, 1, 1), (5, 0, 1), (7, 0, 2), (7, 2, 2), (11, 3, 2), (11, 4, 2)]:
    FUNCTION[_r * 7 + _f] = _v


def parse_label(label):
    """'Db:maj7/3' -> (root_pc, family) or None for no-chord / unknown quality."""
    if ":" not in label:
        return None
    root, quality = label.split(":", 1)
    fam = FAMILY_OF.get(quality.split("/")[0])
    if fam is None:
        return None
    pc = NOTE[root[0]] + root.count("#") - root[1:].count("b")
    return pc % 12, fam


def intervals_to_family(iv):
    pcs = {0}
    t = 0
    for i in iv:
        t += i
        pcs.add(t % 12)
    if 4 in pcs and 8 in pcs and 7 not in pcs:
        return 5
    if 3 in pcs and 6 in pcs and 7 not in pcs:
        return 4 if 10 in pcs else 3
    if 4 in pcs:
        return 2 if 10 in pcs else 0
    if 3 in pcs:
        return 1
    if 7 in pcs and (5 in pcs or 2 in pcs):
        return 6
    return None
