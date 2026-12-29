"""More HumTrans humming for training (declared 2026-12-23, before this download). Same source and licence as humtrans_r1 (CC-BY-NC-4.0, no commercial use).
Rule: official TRAIN keys, singers F01-F05 and M01 only, songs in our own TRAIN split only, not already in humtrans_r1. Up to 400 per singer, spread evenly over their songs.
Amended 2026-12-23, after about 100 files and before any use: names ending in _U, _D, _DD, _DDD are included. The older rule called them pitch-shifted copies. The HumTrans
paper (section on recording) says they are real recordings, hummed in another octave to suit the singer. Recordings with published corrected start and end times (Dynamic HumTrans, filtered_train) are taken first.
Our 45 dev songs, our 100 test songs, M02-M05, VALID and TEST are not fetched. Only the chosen files are read from the archive (HTTP ranges).
python tools/collect_humtrans_r2.py"""
import hashlib, json, re, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
W = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(W / "tools"))
from collect_humtrans_r1 import KEYS, URL, RangeFile
OUT = W / "datasets/humtrans_r2"; WHO = ("F01", "F02", "F03", "F04", "F05", "M01")
def select():
    songs = set(json.loads((W / "bpdr_sts/results/one_tune/split.json").read_text())["train"]); have = {p.stem for p in (W / "datasets/humtrans_r1/audio").glob("*.wav")}
    with zipfile.ZipFile(W / "datasets/humtrans_labels_gupta/heurestic_filtered_onsets_offsets/filtered_train.zip") as z: good = {Path(n).name.replace("_onsets_offsets.txt", "") for n in z.namelist()}      # recordings with checked start and end times come first
    out = []
    for p in WHO:
        k = sorted((k for k in json.loads(KEYS.read_text())["TRAIN"] if k[:3] == p and k.split("_")[1] in songs and k not in have), key=lambda k: (k not in good, k.split("_")[3], hashlib.sha256(k.encode()).hexdigest()))      # first takes of many songs come first
        out += k[:400]
    return sorted(out, key=lambda k: hashlib.sha256(k.encode()).hexdigest())      # mixed order, so an early stop is still balanced
def fetch(a):
    n, ks = a; rf = RangeFile(URL); zf = zipfile.ZipFile(rf); names = {Path(x).stem: x for x in zf.namelist() if x.lower().endswith(".wav")}; got = {}
    for i, k in enumerate(ks):
        d = OUT / "audio" / f"{k}.wav"
        if k not in names: continue
        if not d.exists(): t = d.with_suffix(".part"); t.write_bytes(zf.read(names[k])); t.replace(d)
        got[k] = hashlib.sha256(d.read_bytes()).hexdigest()
        if i % 40 == 0: print(n, i, len(ks), round(rf.bytes / 1e6), "MB", flush=True)
    return got
if __name__ == "__main__":
    s = select(); (OUT / "audio").mkdir(parents=True, exist_ok=True); per = {p: sum(k[:3] == p for k in s) for p in WHO}; (OUT / "declaration.json").write_text(json.dumps(dict(declared="2026-12-23 before download", source=URL, rule=__doc__, selected=len(s), per_person=per, songs=len({k.split("_")[1] for k in s})), indent=1)); print(len(s), per, flush=True)
    with ThreadPoolExecutor(3) as ex: g = {k: v for q in ex.map(fetch, [(i, s[i::3]) for i in range(3)]) for k, v in q.items()}
    (OUT / "manifest.json").write_text(json.dumps(g, indent=0)); print("done", len(g), "of", len(s))
