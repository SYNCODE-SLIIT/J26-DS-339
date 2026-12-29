"""The key of each full song, from its band and all. python tools/song_labels.py PART OF | all
Label = Krumhansl key of the 60 s around the piece. Kept only when four other parts of the song agree well enough (same relative-major class)."""
import csv, json, sys
from pathlib import Path
import numpy as np, librosa
W = Path(__file__).resolve().parents[2]; J = W / "datasets/mtg-jamendo"; O = W / "bpdr_sts/results/race/song_key"; O.mkdir(parents=True, exist_ok=True)
KS = [np.array(q) - np.mean(q) for q in ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])]
def key(c): s = np.array([np.corrcoef(np.roll(KS[m], k), c)[0, 1] for m in (0, 1) for k in range(12)]); o = np.argsort(-s); return int(o[0]), float(s[o[0]]), float(s[o[0]] - max(s[i] for i in range(24) if cls(i) != cls(int(o[0]))))
def cls(k): return (k % 12 + 3 * (k // 12)) % 12
def order():       # the same choice of songs as separate_voice.py
    T = [r for r in csv.DictReader(open(J / "melody-extraction-pipeline/manifest.csv", encoding="utf8")) if float(r["duration_annotation_sec"]) >= 90]; rng = np.random.default_rng(339); rng.shuffle(T); seen, L = {}, []
    for r in T:
        if seen.get(r["artist_id"], 0) < 2: seen[r["artist_id"]] = seen.get(r["artist_id"], 0) + 1; L.append(r)
    return L
if __name__ == "__main__":
    if sys.argv[1] != "all":
        i, n = int(sys.argv[1]), int(sys.argv[2]); out = []
        for r in order()[i::n]:
            p = J / "vocal-tagged-audio" / r["source_mp3"].split("vocal-tagged-audio/")[1]
            try: x, sr = librosa.load(p, sr=11025, mono=True)
            except Exception as e: print("cannot read", r["track_id"], type(e).__name__); continue
            tu = float(librosa.estimate_tuning(y=x[: 60 * sr], sr=sr)); C = librosa.feature.chroma_cqt(y=x, sr=sr, hop_length=1024, tuning=tu, norm=None, n_octaves=6); C = C / (np.percentile(C.sum(0), 90) + 1e-9); f = sr / 1024; a = .4 * float(r["duration_annotation_sec"]); near = C[:, int(max(0, a - 19) * f):int((a + 41) * f)].mean(1); k, s, gap = key(near); parts = [cls(key(q.mean(1))[0]) for q in np.array_split(C, 4, 1)]; out.append(dict(id=r["track_id"], artist=r["artist_id"], key=k, fit=s, gap=gap, tuning=tu, agree=int(sum(q == cls(k) for q in parts))))
        (O / f"labels_{i}.json").write_text(json.dumps(out)); print(i, len(out), flush=True)
    else: L = [r for p in sorted(O.glob("labels_?.json")) for r in json.loads(p.read_text())]; print(len(L), "songs; parts of the song that agree with the key:", {n: sum(r["agree"] == n for r in L) for n in range(5)}, "| kept with 3 or 4:", sum(r["agree"] >= 3 for r in L), "| minor", round(100 * np.mean([r["key"] > 11 for r in L])), "%")
