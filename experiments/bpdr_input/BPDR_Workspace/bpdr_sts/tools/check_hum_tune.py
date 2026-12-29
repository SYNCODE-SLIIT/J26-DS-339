"""How often does a reading of the hum have the note the person was asked to hum? Development singers only (F01-F05, M01); bad humming is simulated.

"best of 3" assumes that the person always recognises the best version, so it is an upper limit, not a result with people.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import note_repair_eval as E
def one(a):
    from bpdr_sts.hum_tune import HumError, KINDS, hum_notes, read_hum, same_tune
    k, scens = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); res = []
    if len(ref) < 4: return res
    c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for si, s in enumerate(scens):
        c = c0 if E.SCEN[s] is None else E.degrade(t, c0, v, ref, E.SCEN[s], np.random.default_rng([339, si, *k.encode()])); H = hum_notes(t, 440. * 2 ** (np.nan_to_num(c) / 1200), v, en)
        try: r = read_hum(H)
        except HumError: res.append((k[:3], s, len(ref), None, None)); continue
        ok = {}
        for q in KINDS:
            e = np.full(len(ref), np.nan)
            for i, (a0, b0, p) in enumerate(ref):
                ov = [min(b0, h["off"]) - max(a0, h["on"]) for h in H]; j = int(np.argmax(ov))
                if ov[j] > 0: e[i] = 100 * (r["versions"][q][j]["midi"] - 69) - p
            ok[q] = int((np.abs(e - np.nanmedian(e)) < 50).sum())
        V = r["versions"]; res.append((k[:3], s, len(ref), ok, 1 + (not same_tune(V["close"], V["clean"])) + (not same_tune(V["song"], V["clean"]) and not same_tune(V["song"], V["close"]))))
    return res
if __name__ == "__main__":
    import glob, os
    ks = sorted(os.path.basename(p)[:-8] for p in glob.glob(str(E.H / "analysis/*.ref.npz"))); ks = [k for k in ks if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01")][::4]; S = list(E.SCEN); K = ("close", "clean", "song")
    with ProcessPoolExecutor(6) as ex: L = [r for q in ex.map(one, [(k, S) for k in ks], chunksize=2) for r in q]
    out = {}
    for s in S:
        q = [r for r in L if r[1] == s and r[3]]; N = sum(r[2] for r in q); hi = lambda f: round(sum(f(r) for r in q) / N, 3); near = lambda f: round(float(np.mean([f(r) >= .8 * r[2] for r in q])), 3); mx = lambda r: max(r[3].values())
        out[s] = dict(clips=len(q), no_tune=sum(r[1] == s and not r[3] for r in L), right_notes={**{k: hi(lambda r: r[3][k]) for k in K}, "best_of_3": hi(mx)}, clips_80pct_right={**{k: near(lambda r: r[3][k]) for k in K}, "best_of_3": near(mx)}, best_is={k: sum(r[3][k] == mx(r) for r in q) for k in K}, different_versions=round(float(np.mean([r[4] for r in q])), 2)); print(s, out[s])
    (R / "results/hum_tune").mkdir(parents=True, exist_ok=True); (R / "results/hum_tune/dev_check.json").write_text(json.dumps(out, indent=1))
