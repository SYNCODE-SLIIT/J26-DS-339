"""Contour-level evaluation of note repair on HumTrans clips with known intended notes (declared roles; no sealed people).

python tools/note_repair_eval.py dev [grid]   -> F01-F05, M01 (tuning allowed)
python tools/note_repair_eval.py eval         -> M02 only (run after the config is frozen)
Bad singing is SIMULATED by degrading the real pitch contour; 'as_recorded' is the untouched human performance.
"""
import glob, json, os, sys, itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from bpdr_sts.note_repair import PROFILES, RepairConfig, plan_note_repair, frame_energy_db, segment_notes
H = ROOT.parent / "datasets" / "humtrans_r1"; CACHE = ROOT / "results" / "note_repair" / "f0_cache"
SCEN = {  # note offset sd, |drift| over clip, slow wobble, within-note glide sd, onset scoop (cents), interval compression
    "as_recorded": None,
    "mild": (40, 40, 15, 40, 60, 1.0), "bad": (75, 80, 30, 80, 120, 1.0),
    "awful": (110, 120, 45, 120, 180, 1.0), "half_read": (75, 80, 30, 200, 150, 0.75)}

def f0_of(k):
    p = CACHE / f"{k}.npz"
    if not p.is_file():
        import soundfile as sf
        from bpdr_sts.decomposition import extract_f0_independent
        x, sr = sf.read(H / f"audio/{k}.wav", dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        t, f, v, _ = extract_f0_independent(x, sr); CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(p, t=t, f=f, v=v, e=frame_energy_db(x, sr, t))
    z = np.load(p); return z["t"], z["f"], z["v"].astype(bool), z["e"]

def ref_notes(k):
    z = np.load(H / f"analysis/{k}.ref.npz"); n, r = z["nid"], z["ref"]; out = []
    for i in np.unique(n[n >= 0]):
        w = np.flatnonzero(n == i)
        if len(w) >= 4: out.append((w[0] * .02, w[-1] * .02 + .02, float(np.median(r[w]))))
    return out, bool(z["kept"])

def degrade(t, c, v, notes, sc, rng):
    sd, dr, wob, gl, sco, comp = sc; d = np.full(len(t), np.nan); T = max(t[-1], 1e-3); mean = np.mean([n[2] for n in notes])
    for a, b, r in notes:
        w = (t >= a) & (t < b); u = (t[w] - a) / max(b - a, .05)
        d[w] = rng.normal(0, sd) + (comp - 1) * (r - mean) + rng.normal(0, gl) * (u - .5) - sco * rng.random() * np.exp(-(t[w] - a) / .05)
    ok = np.isfinite(d); d = np.interp(np.arange(len(t)), np.flatnonzero(ok), d[ok])
    return c + d + rng.choice([-1, 1]) * dr * t / T + wob * np.sin(2 * np.pi * rng.uniform(.8, 2) * t + rng.uniform(0, 6)) + rng.uniform(-50, 50)

def true_key(notes):  # key of the intended melody: stands in for "the app played the key first"
    pc = (np.array([round(n[2] / 100) for n in notes]) + 9) % 12; d = np.array([n[1] - n[0] for n in notes])
    return max(((k, md) for md in PROFILES for k in range(12)), key=lambda q: float((d * np.log(PROFILES[q[1]][(pc - q[0]) % 12])).sum()))

def errs(t, c, v, notes):
    e = []
    for a, b, r in notes:
        q = (b - a) / 5; w = v & (t >= a + q) & (t < b - q); e.append(np.median(c[w]) - r if w.sum() >= 3 else np.nan)
    e = np.array(e); return e - np.nanmedian(e)

def one(a):
    k, cfgs, scens = a; t, f, v, en = f0_of(k); notes, kept = ref_notes(k); res = []
    if len(notes) < 4: return res
    c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for si, s in enumerate(scens):
        rng = np.random.default_rng([339, si, *k.encode()])
        c = c0 if SCEN[s] is None else degrade(t, c0, v, notes, SCEN[s], rng)
        fd = 440. * 2 ** (np.nan_to_num(c) / 1200.); raw = errs(t, c, v, notes); g = np.isfinite(raw)
        from bpdr_sts.gate import estimate_global_pitch_drift
        dc = estimate_global_pitch_drift(t, fd, v); tv = t[v]; ln = np.clip((t - tv[0]) / (tv[-1] - tv[0]), 0, 1)
        outs = {"unchanged": raw, "current_pipeline": errs(t, c - (np.clip(dc, -250, 250) * ln if abs(dc) >= 65 else 0), v, notes)}
        seg = segment_notes(t, c, v, en)
        if len(seg) < 2: continue
        fix = lambda **kw: errs(t, c + plan_note_repair(t, fd, v, en, segments=seg, **kw)["correction_cents"], v, notes)
        outs["snap"] = fix(method="snap")
        for name, cfg in cfgs.items(): outs[name] = fix(cfg=cfg)
        outs["context_known_key"] = fix(key_hint=true_key(notes))
        for m, e in outs.items():
            r0 = np.abs(raw[g]) < 50; r1 = np.abs(e[g]) < 50
            res.append((k[:3], kept, s, m, int(g.sum()), int(r1.sum()), float(np.abs(e[g]).mean()), int(r0.sum()), int((r0 & ~r1).sum())))
    return res

def table(R, methods, scens, sel=lambda r: True):
    T = {}
    for s in scens:
        for m in methods:
            q = [r for r in R if r[2] == s and r[3] == m and sel(r)]
            if q:
                N = sum(r[4] for r in q); T[f"{s}|{m}"] = dict(clips=len(q), notes=N, right_note=round(sum(r[5] for r in q) / N, 4),
                    mean_abs_cents=round(float(np.average([r[6] for r in q], weights=[r[4] for r in q])), 1), good_notes_broken=round(sum(r[8] for r in q) / max(sum(r[7] for r in q), 1), 4))
    return T

if __name__ == "__main__":
    mode = sys.argv[1]; people = ("M02",) if mode == "eval" else ("F01", "F02", "F03", "F04", "F05", "M01")
    ks = sorted(os.path.basename(p)[:-8] for p in glob.glob(str(H / "analysis/*.ref.npz"))); ks = [k for k in ks if k[:3] in people]
    base = RepairConfig(); cfgs = {"context": base}; scens = list(SCEN)
    if mode == "dev": ks = ks[::4]                              # every 4th clip: enough for tuning, about a minute
    if len(sys.argv) > 2:
        scens = ["as_recorded", "bad", "half_read"]
        for a, r, o, st in itertools.product((70., 100.), (70., 150.), (.6, 1.2), (0., .1)): cfgs[f"a{a:.0f}_r{r:.0f}_k{o}_s{st}"] = replace(base, sigma_abs_cents=a, sigma_rel_cents=r, key_weight=o, step_weight=st)
    with ProcessPoolExecutor(4) as ex: R = [r for q in ex.map(one, [(k, cfgs, scens) for k in ks], chunksize=2) for r in q]
    methods = ["unchanged", "current_pipeline", "snap", *cfgs, "context_known_key"]
    if len(cfgs) > 1:
        T = table(R, methods, scens); score = {m: np.mean([T[f"{s}|{m}"]["right_note"] for s in scens]) for m in methods}
        for m in sorted(score, key=score.get)[::-1][:8] + ["unchanged", "snap", "context", "context_known_key"]: print(f"{score[m]:.4f}", m, {s: (T[f"{s}|{m}"]["right_note"], T[f"{s}|{m}"]["good_notes_broken"]) for s in scens})
    else:
        out = {"mode": mode, "people": people, "config": asdict(base), "scenarios": SCEN, "all": table(R, methods, scens), "kept_only": table(R, methods, scens, lambda r: r[1])}
        out["per_person"] = {p: table(R, methods, scens, lambda r, p=p: r[0] == p) for p in people}
        (ROOT / "results/note_repair").mkdir(parents=True, exist_ok=True); (ROOT / f"results/note_repair/{mode}_results.json").write_text(json.dumps(out, indent=1))
        for k, x in out["all"].items(): print(k.ljust(32), x)
