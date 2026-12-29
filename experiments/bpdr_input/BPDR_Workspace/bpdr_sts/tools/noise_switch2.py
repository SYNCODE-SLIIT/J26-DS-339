import sys
from noise_switch import *
OT = R / "results/noise_switch2"; OT.mkdir(exist_ok=True)
def differ(x):
    """share of the moments called voice by the usual pitch line where SwiftF0 hears none (or another pitch, 2 semitones), and room loudness; level made equal first"""
    x = x * (.5 / max(np.abs(x).max(), 1e-6)); t, f, v = F0(x.astype(np.float32), H.SR)[:3]; f = np.nan_to_num(np.asarray(f, float)); v = np.asarray(v, bool) & (f > 0); st, p, c = swift(x); i = np.clip(np.searchsorted(st, t), 0, len(st) - 1); near = binary_dilation(c >= .5, iterations=2)[i]; far = np.abs(12 * np.log2(np.where(v, f, 1) / p[i])) > 2
    return [float((~near)[v].mean()) if v.any() else 1., float((~near | far)[v].mean()) if v.any() else 1.] + room(x)
if __name__ == "__main__":
    if sys.argv[1] == "show":
        D = {}; [D.update(json.loads(f.read_text())) for f in OT.glob("?.json")]; G = {}
        for k, v in D.items(): G.setdefault("too_loud" if k.endswith("_loud") else k.rsplit("_", 1)[1] if k.startswith("cond_") else k.split("_")[0] + " (all)", []).append((v, k))
        for g, V in G.items(): W = np.array([v for v, _ in V]); q = lambda a: " ".join(f"{z:6.2f}" for z in np.nanpercentile(a, [0, 25, 50, 75, 95, 100])); print(f"{g:12s} {len(W):3d} | none {q(W[:, 0])} | none or other {q(W[:, 1])} | room {q(W[:, 2])}")
    else:
        i, m = int(sys.argv[1]), int(sys.argv[2]); J = [("cond_" + p.parent.name, p) for p in sorted((B / "files").glob("*/input.wav"))] + [("sung_" + p.parent.name, p) for p in sorted((O / "component").glob("*/input.wav"))] + [("hum_" + p.parent.name, p) for p in sorted((O / "hums").glob("*/input.wav"))]
        torch.set_num_threads(1); (OT / f"{i}.json").write_text(json.dumps({n: differ(load(p)[: 12 * H.SR]) for n, p in J[i::m]}))
