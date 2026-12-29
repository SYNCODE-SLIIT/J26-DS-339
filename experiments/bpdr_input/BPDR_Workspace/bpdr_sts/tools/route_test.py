"""Test R: right start (50 ms) and right pitch (50 cents) on the held-out Vocadito singers. python tools/route_test.py GAME_DIR"""
from song_key import *
from game_read import read as gread
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching as match
G = Path(sys.argv[1]); torch.set_num_threads(4); Ms, cut = finders()
def f1(a, b, cents=50):
    """a, b: [on, semitone]; one note may be used once"""
    if not len(a) or not len(b): return 0.
    ok = (np.abs(a[:, None, 0] - b[None, :, 0]) <= .05) & (np.abs(a[:, None, 1] - b[None, :, 1]) * 100 <= cents); return 200 * (match(csr_matrix(ok.astype(int)), perm_type="column") >= 0).sum() / (len(a) + len(b))
arr = lambda N: np.array([[n["on"], n["cents"] / 100 + 69] for n in N]).reshape(-1, 2)
from bpdr_sts import voice_kind
L, who, kind = [], [], []
for n in RF.HELD:
    r = RF.clip(n); T = [np.c_[q[:, 0], 12 * np.log2(q[:, 2] / 440) + 69] for q in r["T"]]; ours, game = arr(read(Ms, cut, r)[0]), arr(gread(G / "out_voc" / f"vocadito_{n}.csv", r)); L.append([np.mean([f1(ours, t) for t in T]), np.mean([f1(game, t) for t in T]), f1(T[0], T[1]), np.mean([f1(ours, t, 1e9) for t in T]), np.mean([f1(game, t, 1e9) for t in T])]); who.append(str(RF.who[n])); x, sr = sf.read(RF.V / f"Audio/vocadito_{n}.wav", dtype="float32"); kind.append(voice_kind.tell(x if x.ndim == 1 else x.mean(1), sr, r["t"], r["f"], r["v"])["kind"])
L, who = np.array(L), np.array(who); u = np.unique(who); m = np.array([L[who == w].mean(0) for w in u]); d = m[:, 1] - m[:, 0]; B_ = d[np.random.default_rng(0).integers(0, len(u), (4000, len(u)))].mean(1)
print(len(L), "recordings", len(u), "singers | recognised as", {k: kind.count(k) for k in set(kind)}); print("start and pitch: ours %.1f  GAME %.1f  the two human listeners against each other %.1f | start only: ours %.1f GAME %.1f" % tuple(m.mean(0))); print("GAME minus ours", round(d.mean(), 1), np.percentile(B_, [2.5, 97.5]).round(1), "singers better/worse", (d > 0).sum(), (d < 0).sum())
