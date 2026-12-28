from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
DATA, CKPT, RUNS, FIGS = (ROOT / n for n in ("data", "checkpoints", "runs", "figures"))

TRACKS = REPO / "datasets/yt-music/extraction/tracks"
OLD_WINDOWS = REPO / "datasets/mtg-jamendo/phase3-prepared/windows_v2_7family_timing_provisional.jsonl"
HOOKTHEORY = REPO / "experiments/pasan/dataset/Hooktheory.json"

FAMILIES = ["MAJ", "MIN", "DOM", "DIM", "HDIM", "AUG", "SUS"]
N_CHORDS = 84
GENRES = ["Blues", "Christian & Gospel", "Country", "Dance & Electronic", "Folk & Acoustic",
          "Hip-Hop", "Indie & Alternative", "Jazz", "Latin", "Metal", "Pop", "R&B & Soul",
          "Reggae", "Rock"]
ROMAN = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]


def chord_name(c):
    return f"{ROMAN[c // 7]}:{FAMILIES[c % 7]}"
