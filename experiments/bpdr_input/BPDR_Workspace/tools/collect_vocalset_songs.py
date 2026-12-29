"""Fetch only the sung song clips of VocalSet (CC BY 4.0, 10.5281/zenodo.1442513) and their note labels from Annotated-VocalSet (CC BY 4.0, 10.5281/zenodo.7061507).
python tools/collect_vocalset_songs.py PART OF"""
import sys, zipfile
from pathlib import Path
from collect_humtrans_r1 import RangeFile
D = Path(__file__).resolve().parents[1] / "datasets/vocalset_songs"; A = "https://zenodo.org/api/records/1442513/files/VocalSet11.zip/content"; N = "https://zenodo.org/api/records/7061507/files/Annotated%20VocalSet.zip/content"
i, m = int(sys.argv[1]), int(sys.argv[2])
def get(url, pick, to):
    z = zipfile.ZipFile(RangeFile(url)); L = sorted((q for q in z.infolist() if pick(q.filename)), key=lambda q: q.header_offset); L = L[len(L) * i // m: len(L) * (i + 1) // m]
    for q in L:
        p = D / to(q.filename); p.parent.mkdir(parents=True, exist_ok=True)
        if not p.is_file(): t = p.with_suffix(".part"); t.write_bytes(z.read(q)); t.replace(p)
    print(to.__name__, len(L), flush=True)
def audio(f): return "audio/" + f.split("/")[-1]
def notes(f): return "labels/" + f.split("/")[1].replace(" ", "_") + "/" + f.split("/")[-1]
song = lambda f: f.split("/")[-1].split("_")[1:2] and f.split("/")[-1].split("_")[1] in ("row", "caro", "dona")
get(N, lambda f: f.endswith(".csv") and "with file header/" in f and "without" not in f and (("/straight/" in f or "/vibrato/" in f) and song(f) or "/straight/f1_scales" in f), notes)
get(A, lambda f: "/excerpts/" in f and ("/straight/" in f or "/vibrato/" in f) and f.endswith(".wav") and "/._" not in f, audio)
