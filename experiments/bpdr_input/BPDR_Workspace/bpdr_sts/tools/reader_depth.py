"""Gentlest setting (rules in PLAN.md).  python tools/reader_depth.py PART OF | all"""
import reader_shape as S; from reader_shape import *
import csv
SET = [(18, 12), (12, 8), (9, 6), (6, 4)]; WHO = {int(r["track_id"]): r["singer_id"] for r in csv.DictReader(open(VOC / "vocadito_metadata.csv"))}; ONE = [n for n in range(1, 41) if min(m for m in WHO if WHO[m] == WHO[n]) == n]
def load(n):
    x, sr = sf.read(VOC / f"Audio/vocadito_{n}.wav"); x = (x if x.ndim == 1 else x.mean(1))[: 20 * sr]; c = json.loads((O / f"voc_{n}.json").read_text()); T = np.array(c["ours"]).reshape(-1, 3); T[:, 2] -= c["own"]; return x / max(1, np.abs(x).max() / .95), sr, T, np.array(c["read"]["original"]).reshape(-1, 3), c
if __name__ == "__main__":
    if sys.argv[1] != "all":
        for b, a in SET:
            for n in ONE[int(sys.argv[1])::int(sys.argv[2])]:
                p = O / f"depth_{b}_{n}.json"
                if p.is_file(): continue
                S.DB_B, S.DB_A = float(b), float(a); x, sr, T, first, c = load(n); t = time.time(); y, k, now = shape(x, sr, T, first, 2); g = 20 * np.log10(gain(k, T[:, 0], len(x), sr)); p.write_text(json.dumps(dict(read=now.tolist(), k=k.tolist(), on=T[:, 0].tolist(), touched=float((g < -1).mean()), deepest=float(g.min()), s=time.time() - t)))
        sys.exit()
    f = lambda a, c: np.mean([f1(np.array(a).reshape(-1, 3), np.c_[np.array(l)[:, :2], np.round(np.array(l)[:, 2])]) for l in c["labels"]]); C = {n: load(n)[4] for n in ONE}; o = np.array([f(C[n]["read"]["original"], C[n]) for n in ONE]); full = np.array([f(json.loads((O / f"shape_{n}.json").read_text())["read"]["loudness, our notes"], C[n]) for n in ONE]) - o; print(len(ONE), "singers, original %.1f, first version %+.1f" % (o.mean(), full.mean()))
    for b, a in SET: D = [json.loads((O / f"depth_{b}_{n}.json").read_text()) for n in ONE]; d = np.array([f(q["read"], C[n]) for q, n in zip(D, ONE)]) - o; print(f"{b}/{a} dB, 2 rounds: gain {d.mean():+.1f} = {100 * d.mean() / full.mean():.0f}% of it, singers up/down {(d > 0).sum()}/{(d < 0).sum()}, sound changed {100 * np.mean([q['touched'] for q in D]):.1f}%, seconds {np.mean([q['s'] for q in D]):.0f}")
