"""For the paper, information only (both hum tests are already scored and spent; nothing is chosen from this): other readers on the UNTOUCHED test hums.
python tools/paper_controls.py run PART OF | score"""
from window_study import *
from version2 import *
O21 = R / "results/paper_controls"; O21.mkdir(exist_ok=True)
def files(): return [("first", p) for p in sorted((R / "results/version2").glob("test_*.json"))] + [("second", p) for p in sorted((R / "results/version23").glob("test2_*.json"))]
def run(i, m):
    torch.set_num_threads(1); half = reader(2048)
    for part, p in files()[i::m]:
        f = O21 / p.name
        if f.is_file(): continue
        q = json.loads(p.read_text()); x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]; x = x * min(1., .98 / np.abs(x).max()); f.write_text(json.dumps(dict(part=part, half=half(x).tolist(), basic=AR(basic(x)).tolist())))
def score():
    rng = np.random.default_rng(0)
    for part, new in (("first", "two"), ("second", "routed")):
        Q = [(json.loads(p.read_text()), json.loads((O21 / p.name).read_text())) for w, p in files() if w == part]; who = np.array([q["name"][:3] for q, _ in Q]); F = lambda g: np.array([f1(whole(AR(g(q, c))), AR(q["labels"][0])) for q, c in Q]); V = {"untouched": F(lambda q, c: q["before"]), "half window, untouched": F(lambda q, c: c["half"]), "Basic Pitch, untouched": F(lambda q, c: c["basic"]), "our method": F(lambda q, c: q[new])}; print(f"\n{part} hum test: {len(Q)} hums")
        for k, v in V.items(): d = V["our method"] - v; g = np.array([d[who == w].mean() for w in np.unique(who)]); print(f"  {k:24s} {v.mean():.1f} by person {np.mean([v[who == w].mean() for w in np.unique(who)]):.1f} | our method minus this {g.mean():+.1f} {np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5]).round(1)}")
if __name__ == "__main__": score() if sys.argv[1] == "score" else run(int(sys.argv[2]), int(sys.argv[3]))
