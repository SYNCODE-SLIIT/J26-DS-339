"""Second look: strong copy plus a gate from SwiftF0 (others' tool, MIT), for our models only. Practice recordings, made-up noise. python tools/noise_ear2.py PART OF | score"""
import sys; sys.argv_ = sys.argv
from noise_ear import *
sys.path.append(str(R.parent / "readers/swift_f0")); OF = R / "results/noise_ear2"; OF.mkdir(exist_ok=True); _S = []
from scipy.ndimage import gaussian_filter1d, binary_dilation, binary_opening, binary_closing
def swift(x):
    import swift_f0
    if not _S: _S.append(swift_f0.SwiftF0(threads=1))
    r = _S[0].detect(x.astype(np.float32), H.SR, 60, 1100); return np.asarray(r.timestamps), np.asarray(r.pitch_hz), np.asarray(r.confidence)
def sure(x, th, short=.06):
    t, p, c = swift(x); step = t[1] - t[0]; v = c >= th; n = max(1, round(short / step)); v = binary_closing(np.pad(v, 9), np.ones(3))[9:-9]; return t, p, c, binary_opening(v, np.ones(n))
def gated(x, th, how):
    z, t, f, v = ear(strong(x)); st, p, c, s = sure(x, th); near = np.clip(np.searchsorted(st, t), 0, len(st) - 1); on, ps = s[near], p[near]; f, v = np.array(f, float), np.asarray(v, bool)
    if "gate" in how: ok = np.isfinite(f) & (f > 0); v = v & on & (np.abs(12 * np.log2(np.where(ok, f, 1) / ps)) < 1)
    if "swap" in how: f = np.where(on, ps, f); v = on
    if "mute" in how: g = np.interp(np.arange(len(z)) / H.SR, st, binary_dilation(s, iterations=max(1, round(.03 / (st[1] - st[0])))).astype(float)); k = int(.01 * H.SR); g = gaussian_filter1d(g, k); z = z * (10 ** (-40 / 20) + (1 - 10 ** (-40 / 20)) * g).astype(z.dtype)
    return z, t, np.where(v, f, np.nan) if "swap" in how else f, v
WAYS2 = {f"{h} {th}": (th, h) for h in ("gate", "gate+mute", "swap", "swap+mute") for th in (.5, .8)}
def go2(i, m):
    torch.set_num_threads(1)
    for kind, p in some()[i::m]:
        for w in ("clean", "vacuum", "clock"):
            f = OF / f"{kind}_{p.parent.name}_{w}.json"
            if f.is_file(): continue
            x = load(B / "files" / f"{kind}_{p.parent.name}_{w}/input.wav"); out = dict(kind=kind, name=p.parent.name, way=w)
            for n, (th, h) in WAYS2.items():
                q = gated(x, th, h); out[n] = notes(q, q); c = voice_kind.tell(q[0], H.SR, *q[1:])["chance"]; out[n + " kind"] = max(c, key=c.get) if c else ""
            f.write_text(json.dumps(out))
if __name__ == "__main__":
    if sys.argv[1] == "score":
        import noise_ear; noise_ear.OE = OF; noise_ear.score3()
    else: go2(int(sys.argv[1]), int(sys.argv[2]))
