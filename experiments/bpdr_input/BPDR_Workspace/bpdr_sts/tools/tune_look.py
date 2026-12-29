"""The one look at MTG-QBH: how often does the frozen finder ask about real singing? python tools/tune_look.py"""
import io, json, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R.parent / "tune_helper"), str(R.parent / "component1")]; Z = R.parent / "datasets/mtg_qbh/MTG-QBH.zip"
def one(n):
    from math import gcd; from scipy.signal import resample_poly; from tune_helper.find import unclear
    x, sr = sf.read(io.BytesIO(zipfile.ZipFile(Z).read(n)), always_2d=True); x = x.mean(1)[: 20 * sr]; g = gcd(sr, 22050); x = x if sr == 22050 else resample_poly(x, 22050 // g, sr // g); return dict(n=n, seconds=len(x) / 22050, **unclear(x, 22050))
if __name__ == "__main__":
    f = R / "results/tune_check_1s/mtg_look.json"
    if f.is_file(): sys.exit("already looked")
    N = [n for n in zipfile.ZipFile(Z).namelist() if n.endswith(".wav")]
    with ProcessPoolExecutor(3) as E: Q = list(E.map(one, N, chunksize=4))
    f.write_text(json.dumps(Q)); a = np.array([len(q["parts"]) > 0 for q in Q]); print(len(Q), "recordings, asked about", int(a.sum()), f"= {100 * a.mean():.1f}%", "| half or more unclear:", sum(q["share"] >= .5 for q in Q), [(q["n"][6:], q["parts"], q["share"]) for q in Q if q["parts"]][:14])
