"""Do real humming mistakes look like the ones we make by computer? Real = hummed pitch minus the written note (whole-tune shift taken out), HumTrans training people. python tools/bpdr_real_mistakes.py"""
from bpdr_frames import *
from pilot_takes_parts import bad
import note_repair_eval as E
def errors(r, notes):
    T = r["T"]; on = np.array([x["on"] for x in notes]); c = 69 + np.array([x["cents"] for x in notes]) / 100; j = np.abs(T[:, 0][:, None] - on[None]).argmin(1); ok = np.abs(T[:, 0] - on[j]) < .1; d = (c[j] - T[:, 2]) * 100; d = d - np.median(d[ok]); return np.where(ok & (np.abs(d) < 600), d, np.nan)
def describe(L):
    x, y, s, e, st, w, big = [], [], [], [], [], [], []
    for T, d in L:
        a, b = d[:-1], d[1:]; k = np.isfinite(a) & np.isfinite(b); x += list(a[k]); y += list(b[k]); g = np.diff(T[:, 2])[k]; s += list(g); e += list((b - a)[k]); st += list(d[np.isfinite(d)]); w += list(np.abs(d[np.isfinite(d)]) > 50)
    x, y, s, e, st = map(np.array, (x, y, s, e, st)); q = np.abs(s) >= 3; z = np.sign(s[q]) * e[q]; clip = lambda v: np.clip(v, -200, 200)
    return dict(notes=len(st), typical_size_cents=round(float(np.median(np.abs(st)))), wrong_by_more_than_50=round(100 * float(np.mean(w)), 1), next_note_wrong_the_same_way=round(float(np.corrcoef(clip(x), clip(y))[0, 1]), 2), after_wrong_note_next_also_wrong=round(100 * float(np.mean(np.abs(y[np.abs(x) > 50]) > 50)), 1), jumps_made_smaller_by_cents=round(float(np.median(z)), 1))
R = TK.prepare(); real = [(r["T"], errors(r, r["notes"])) for r in R]; fake = [(r["T"], (lambda n: np.where(np.isfinite(d), n - np.median(n), np.nan))(mistakes(r["T"], "bad", rng_of(r["k"], "f")))) for r, (_, d) in zip(R, real)]
sd = np.nanstd(np.concatenate([np.clip(d, -200, 200) for _, d in real])); small = [(T, np.where(np.isfinite(d), np.random.default_rng(i).normal(0, sd, len(d)), np.nan)) for i, (T, d) in enumerate(real)]
res = dict(real=describe(real), ours_bad=describe(fake), independent_same_size=describe(small), by_person={w: describe([q for q, r in zip(real, R) if r["k"][:3] == w]) for w in RD.WHO}); OUT.mkdir(parents=True, exist_ok=True); (OUT / "real_mistakes.json").write_text(json.dumps(res, indent=1))
for k in ("real", "ours_bad", "independent_same_size"): print(k, res[k])
for w, d in res["by_person"].items(): print(w, d)
