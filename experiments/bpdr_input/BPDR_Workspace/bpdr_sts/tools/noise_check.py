"""Which noise remover setting may be used for what people hear? Rule in PLAN.md. python tools/noise_check.py run PART OF | score"""
import json, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; W = R.parent; sys.path[:0] = [str(W / "component1_v2"), str(W / "noise_tool/lib")]
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
O = R / "results/noise_check"; O.mkdir(exist_ok=True); B = R / "results/reader_loop"; ESC = W / "datasets/environmental_noise"; SR = 22050
NOISE = dict(vacuum="1-100210-A-36", rain="1-17367-A-10", clock="1-21934-A-38"); SETS = [(m, l) for m in (2, 8) for l in (None, 12.)]
J = sorted((B / "hums").glob("*/input.wav"))[1::9][:6] + sorted((B / "component").glob("*/input.wav"))[1::5][:6]
def level(x): return 10 * np.log10(np.convolve(x ** 2, np.ones(441) / 441, "same")[::220] + 1e-10)
def run(i, m):
    from component1.handover import _load, _to_rate, listen; from dpdfnet import api, onnx_backend as X; from voice_page.join import pitch
    net = {k: X.build_runtime_model(W / f"noise_tool/models/dpdfnet{k}_48khz_hr.onnx") for k in (2, 8)}
    for n in range(i, len(J), m):
        f = O / f"{n:02d}.json"
        if f.is_file(): continue
        x = _to_rate(*_load(J[n]))[: 10 * SR]; x = x * .5 / np.abs(x).max(); T = listen(x)["notes"]; L0 = level(x); on, near = np.zeros(len(L0), bool), np.zeros(len(L0), bool)
        for a, d, _ in T: on[int(a * 100) + 3: int((a + d) * 100) - 2] = 1; near[max(0, int(a * 100) - 15): int((a + d) * 100) + 25] = 1
        on &= L0 > np.percentile(L0[on], 95) - 30; gap = ~near; p0 = pitch(x); loud = np.sqrt(np.mean(x[np.abs(x) > .02 * np.abs(x).max()] ** 2)); out = {}
        for way in ("clean", *NOISE):
            y = x
            if way != "clean": z, r = sf.read(ESC / f"{NOISE[way]}.wav"); z = resample_poly(z if z.ndim == 1 else z.mean(1), 147, 294) if r == 44100 else z; z = np.tile(z, len(x) // len(z) + 1)[: len(x)]; y = x + z * loud / np.sqrt(np.mean(z ** 2)) * 10 ** -.5
            Ly = level(y)
            made = {}
            for k in (2, 8): t = time.time(); made[k] = (api._enhance_with_runtime(y, SR, runtime=net[k], model_sample_rate=48000).astype(float), time.time() - t)
            for k, lim in SETS:
                c, s = made[k]; g = 10 ** (-lim / 20) if lim else 0.; c = g * y + (1 - g) * c; Lc = level(c); p = pitch(c); ok = np.isfinite(p) & np.isfinite(p0) & on[: len(p0)][: len(p)] if len(p) == len(p0) else None
                a = np.fft.rfft(x, 2 * len(x)); lag = np.fft.irfft(np.conj(a) * np.fft.rfft(c, 2 * len(x))); lag = int(np.argmax(lag)); lag = lag - 2 * len(x) if lag > len(x) else lag
                out[f"{way}|{k}|{lim}"] = dict(lost=100 * float(np.mean((Lc - L0)[on] < -6)), cents=100 * float(np.median(np.abs(p - p0)[ok])), voiced=float(ok[on[: len(p0)]].mean()), quieter=float(np.mean((Ly - Lc)[gap])) if gap.sum() > 20 else None, lag_ms=1000 * lag / SR, sec=s * 10 / (len(x) / SR))
        f.write_text(json.dumps(dict(name=str(J[n].parent.name), kind="hum" if n < 6 else "sung", out=out))); print(n, flush=True)
def plain():
    """the plain filter of component1/clean.py, same recordings and measures"""
    from component1.handover import _load, _to_rate, listen; from component1.clean import clean; from voice_page.join import pitch
    D = {}
    for n in range(len(J)):
        x = _to_rate(*_load(J[n]))[: 10 * SR]; x = x * .5 / np.abs(x).max(); T = listen(x)["notes"]; L0 = level(x); on, near = np.zeros(len(L0), bool), np.zeros(len(L0), bool)
        for a, d, _ in T: on[int(a * 100) + 3: int((a + d) * 100) - 2] = 1; near[max(0, int(a * 100) - 15): int((a + d) * 100) + 25] = 1
        on &= L0 > np.percentile(L0[on], 95) - 30; gap = ~near; p0 = pitch(x); loud = np.sqrt(np.mean(x[np.abs(x) > .02 * np.abs(x).max()] ** 2))
        for way in ("clean", *NOISE):
            y = x
            if way != "clean": z, r = sf.read(ESC / f"{NOISE[way]}.wav"); z = resample_poly(z if z.ndim == 1 else z.mean(1), 147, 294) if r == 44100 else z; z = np.tile(z, len(x) // len(z) + 1)[: len(x)]; y = x + z * loud / np.sqrt(np.mean(z ** 2)) * 10 ** -.5
            t = time.time(); N = T if way == "clean" else listen(y / max(1, np.abs(y).max()))["notes"]; t = time.time(); c, how = clean(y, N); s = time.time() - t; Lc = level(c); p = pitch(c); ok = np.isfinite(p) & np.isfinite(p0) & on[: len(p0)]
            D.setdefault(way, []).append((n < 6, 100 * np.mean((Lc - L0)[on] < -6), 100 * np.median(np.abs(p - p0)[ok]), np.mean((level(y) - Lc)[gap]) if gap.sum() > 20 else np.nan, how == "cleaned", s))
    for way, v in D.items(): v = np.array(v, float); h = v[:, 0] > 0; print(f"{way:7s} lost hum {v[h, 1].mean():.1f}% sung {v[~h, 1].mean():.1f}% worst {v[:, 1].max():.1f}% | cents {np.median(v[:, 2]):.1f} | gaps quieter {np.nanmean(v[:, 3]):.1f} dB (n {np.isfinite(v[:, 3]).sum()}, least {np.nanmin(v[:, 3]):.1f}) | cleaned {int(v[:, 4].sum())} of {len(v)} | {v[:, 5].mean():.2f} s")
def score():
    Q = [json.loads(p.read_text()) for p in sorted(O.glob("*.json"))]; print(len(Q))
    for k, lim in SETS:
        for way in ("clean", *NOISE):
            v = lambda key, kind=None: np.array([q["out"][f"{way}|{k}|{lim}"][key] for q in Q if (kind is None or q["kind"] == kind) and q["out"][f"{way}|{k}|{lim}"][key] is not None], float)
            print(f"model {k} limit {lim} {way:7s} lost hum {v('lost', 'hum').mean():5.1f}% sung {v('lost', 'sung').mean():5.1f}% worst {v('lost').max():5.1f}% | cents {np.median(v('cents')):4.1f} | voiced {v('voiced').mean():.2f} | gaps quieter {v('quieter').mean() if len(v('quieter')) else np.nan:5.1f} dB (n {len(v('quieter'))}) | delay {np.abs(v('lag_ms')).max():.2f} ms | {v('sec').mean():.1f} s")
if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else plain() if sys.argv[1] == "plain" else score()
