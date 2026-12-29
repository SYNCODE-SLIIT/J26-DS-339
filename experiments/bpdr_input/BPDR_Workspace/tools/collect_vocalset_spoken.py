"""Fetch only the SPOKEN song clips of VocalSet (CC BY 4.0, 10.5281/zenodo.1442513): the same singers and microphone as datasets/vocalset_songs. python tools/collect_vocalset_spoken.py PART OF"""
import sys, zipfile
from pathlib import Path
from collect_humtrans_r1 import RangeFile
D = Path(__file__).resolve().parents[1] / "datasets/vocalset_spoken/audio"; D.mkdir(parents=True, exist_ok=True); i, m = int(sys.argv[1]), int(sys.argv[2])
z = zipfile.ZipFile(RangeFile("https://zenodo.org/api/records/1442513/files/VocalSet11.zip/content")); L = sorted((q for q in z.infolist() if "spoken" in q.filename and q.filename.endswith(".wav") and "/._" not in q.filename), key=lambda q: q.header_offset); print(len(L), round(sum(q.compress_size for q in L) / 1e6), "MB", L[0].filename if L else "")
for q in L[len(L) * i // m: len(L) * (i + 1) // m]:
    p = D / q.filename.split("/")[-1]
    if not p.is_file(): t = p.with_suffix(".part"); t.write_bytes(z.read(q)); t.replace(p)
