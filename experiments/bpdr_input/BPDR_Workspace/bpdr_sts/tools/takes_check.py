"""How often would the page ask wrongly? Real complete practice recordings have no false start that we know of, so every question is counted as one too many. Then false starts and early stops cut from REAL hums (put together by us, so only a first look)."""
import sys; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R.parent / "component1_v2")]; O = R / "results/reader_loop"
def one(p):
    from component1.handover import _load, _to_rate, SR; from voice_page import takes as K; x, sr = _load(p); x = _to_rate(x, sr)[: 20 * SR]; r = K.look(x); c = K.pitch(x); i = np.flatnonzero(np.isfinite(c)); out = dict(kind="hum" if "hums" in str(p) else "sung", name=p.parent.name, again=r["again"], cut=r["cut"], seconds=len(x) / SR)
    a = i[0] * .01; s = a + 3.2; j = np.flatnonzero(~np.isfinite(c[int(2.2 * 100 + i[0]): int(4.5 * 100 + i[0])])); s = (int(2.2 * 100 + i[0]) + j[0]) * .01 if len(j) else s; z = np.concatenate([x[: int(s * SR)], np.random.default_rng(1).standard_normal(int(.9 * SR)) * 1e-4, x[int(a * SR):]])[: 20 * SR]; q = K.started_again(z); out["made"] = bool(q and abs(q[1] - (s + .9)) < .3); out["made_other"] = bool(q and not out["made"])
    v = np.flatnonzero(np.isfinite(c[: int(.6 * len(c))])); L = [k for k in v if np.isfinite(c[k - 12: k + 12]).all() and k > 200]; out["made_cut"] = K.cut_off(x[: int(L[-1] * .01 * SR)]) if L else None; return out
if __name__ == "__main__":
    P = sorted((O / "hums").glob("*/input.wav")) + sorted((O / "component").glob("*/input.wav"))
    with ProcessPoolExecutor(2) as ex: Q = list(ex.map(one, P))
    for k in ("hum", "sung"): Z = [q for q in Q if q["kind"] == k]; print(k, len(Z), "| asked 'did you start again' on complete takes:", sum(bool(q["again"]) for q in Z), [(q["name"], np.round(q["again"], 1).tolist()) for q in Z if q["again"]][:8], "| asked 'did it stop early':", sum(q["cut"] for q in Z), "| made false starts found", sum(q["made"] for q in Z), "other place", sum(q["made_other"] for q in Z), "| made early stops found", sum(bool(q["made_cut"]) for q in Z), "of", sum(q["made_cut"] is not None for q in Z))
