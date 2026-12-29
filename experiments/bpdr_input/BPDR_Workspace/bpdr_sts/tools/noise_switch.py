"""How loud is the room against the voice? Two numbers per recording, no labels used. python tools/noise_switch.py PART OF | show"""
import sys
from noise_ear2 import *
OS = R / "results/noise_switch"; OS.mkdir(exist_ok=True)
def room(x):
    """level (dB, against the voice) of the moments without voice: the middle one, and the loud ones (ticks). nan with under 0.3 s of such moments"""
    t, p, c = swift(x); s = binary_dilation(c >= .5, iterations=5); h = (t[1] - t[0]) / 2; L = np.array([10 * np.log10(np.mean(x[max(0, int((a - h) * H.SR)): int((a + h) * H.SR) + 1] ** 2) + 1e-12) for a in t]); v = L[c >= .5]; q = L[~s]
    return [float(np.percentile(q, k) - np.median(v)) for k in (50, 90)] + [len(q) * 2 * h] if len(v) and len(q) * 2 * h >= .3 else [float("nan")] * 2 + [len(q) * 2 * h]
def go3(i, m):
    torch.set_num_threads(1); J = [("cond_" + p.parent.name, p) for p in sorted((B / "files").glob("*/input.wav"))] + [("sung_" + p.parent.name, p) for p in sorted((O / "component").glob("*/input.wav"))] + [("hum_" + p.parent.name, p) for p in sorted((O / "hums").glob("*/input.wav"))]
    f = OS / f"{i}.json"; f.write_text(json.dumps({n: room(load(p)[: 12 * H.SR]) for n, p in J[i::m]}))
def show():
    D = {}; [D.update(json.loads(f.read_text())) for f in OS.glob("?.json")]; G = {}
    for k, v in D.items(): G.setdefault(k.rsplit("_", 1)[1] if k.startswith("cond_") and not k.endswith("_loud") else "too_loud" if k.startswith("cond_") else k.split("_")[0] + " (all, untouched)", []).append(v)
    for g, V in G.items(): V = np.array(V); n = np.isnan(V[:, 0]).sum(); W = V[~np.isnan(V[:, 0])]; print(f"{g:24s} n {len(V):3d} no pause {n} | middle: least {W[:, 0].min():.0f} half {np.median(W[:, 0]):.0f} 95% {np.percentile(W[:, 0], 95):.0f} most {W[:, 0].max():.0f} | loud moments: least {W[:, 1].min():.0f} half {np.median(W[:, 1]):.0f} 95% {np.percentile(W[:, 1], 95):.0f} most {W[:, 1].max():.0f}")
if __name__ == "__main__": show() if sys.argv[1] == "show" else go3(int(sys.argv[1]), int(sys.argv[2]))
