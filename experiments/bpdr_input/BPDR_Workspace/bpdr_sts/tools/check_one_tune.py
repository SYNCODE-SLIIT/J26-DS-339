"""One Tune against today's rules, on songs it never saw. python tools/check_one_tune.py dev NAME [NAME ...]

dev = development singers on the 45 held-out songs. Each hum goes through the whole path: pitch curve -> (computer-made mistakes) -> notes -> tune.
A note is right when it is within half a semitone after removing one shift for the whole clip. "best of 3" assumes the person always picks the best one.
Intervals resample songs. The one-time M02 test needs a declaration first and is not in this file on purpose.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import note_repair_eval as E
OUT = R / "results/one_tune"; _M = {}; _T = {}
def extra(k, H, use, places, key, ref_shift):
    """key exactly right, same scale (what the chord planner needs), share of note lengths right on the grid (half or double speed allowed)"""
    from bpdr_sts import one_tune_data as D
    if not _T: _T.update(D.load_tunes())
    T = _T["_".join(k.split("_")[1:3])]; kk, mo = D.tune_key(T["midi"], (T["off"] - T["on"]).astype(float)); true = (kk + ref_shift) % 12; rel = lambda a, b: (a + 3 * b) % 12; z = np.load(E.H / f"analysis/{k}.ref.npz")["nid"]; ids = np.unique(z[z >= 0]); w = [np.flatnonzero(z == i) for i in ids]; lo, hi = np.array([q[0] * .02 for q in w]), np.array([q[-1] * .02 + .02 for q in w]); L = []
    for h, u, p in zip(H, use, places):
        ov = np.minimum(hi, h["off"]) - np.maximum(lo, h["on"]); j = int(ov.argmax())
        if u and ov[j] > .02 and ids[j] < len(T["on"]) and (not L or T["on"][ids[j]] > L[-1][0]): L.append((T["on"][ids[j]], p))
    a = np.diff(np.array(L, float), axis=0) if len(L) > 2 else np.zeros((0, 2)); t = max((float(np.mean(np.abs(a[:, 1] * f - a[:, 0]) < .5)) for f in (.5, 1, 2)), default=0.0) if len(a) else 0.0; return [int(true == key[0] and mo == key[1]), int(rel(true, mo) == rel(*key)), t]
def score(H, midi, use, ref):
    e = np.full(len(ref), np.nan)
    for i, (a, b, p) in enumerate(ref):
        ov = [min(b, h["off"]) - max(a, h["on"]) if u else -1 for h, u in zip(H, use)]; j = int(np.argmax(ov))
        if ov[j] > 0: e[i] = 100 * (midi[j] - 69) - p
    return int((np.abs(e - np.nanmedian(e)) < 50).sum()) if np.isfinite(e).any() else 0
def answers(m, H, clue=1):
    """Main answer plus the two likeliest others that differ in at least a tenth of the notes."""
    from bpdr_sts import one_tune as O
    on, off, c = (np.array([h[k] for h in H]) for k in ("on", "off", "cents")); t, p = O.features(on, off, c, clue); p = np.concatenate([p, O.hints(c, on, off)], 1) if m.cfg.hints else p; mid = O.middle(c) / 100 + 69; first = O.write(m, t, p, clue)[0]; got = [first]
    for r in sorted(O.write(m, t, p, clue, 12, .9), key=lambda r: -r["logp"]):
        if len(got) < 3 and all(np.mean((r["note"] != g["note"]) | (r["act"] != g["act"])) >= .1 for g in got): got.append(r)
    out = []
    for g in got:
        n = g["note"].astype(float) + mid; last = 0
        for i in range(len(n)):
            if g["act"][i] == O.JOIN: n[i] = n[last]
            elif g["act"][i] == O.KEEP: last = i
        ln = np.where(g["act"] == O.KEEP, g["length"], 0); out.append((n, g["act"] != O.DROP, np.concatenate([[0], np.cumsum(ln)[:-1]]), (int(g["key"] % 12 + mid) % 12, g["key"] // 12)))
    return out
def one(a):
    import torch; torch.set_num_threads(1)
    from bpdr_sts import one_tune as O; from bpdr_sts.hum_tune import HumError, KINDS, hum_notes, read_hum
    k, names, scens = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); res = []
    if len(ref) < 4: return res
    for n in names:
        if n not in _M: _M[n] = O.load(OUT / n / "best.pt")
    c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for si, s in enumerate(scens):
        c = c0 if E.SCEN[s] is None else E.degrade(t, c0, v, ref, E.SCEN[s], np.random.default_rng([339, si, *k.encode()])); H = hum_notes(t, 440. * 2 ** (np.nan_to_num(c) / 1200), v, en)
        try: rh = read_hum(H); r = rh["versions"]
        except HumError: continue
        q = {x: score(H, [n["midi"] for n in r[x]], [True] * len(H), ref) for x in KINDS}; q["rules_best3"] = max(q.values()); T0 = np.load(E.H / f"analysis/{k}.ref.npz"); 
        from bpdr_sts import one_tune_data as D
        if not _T: _T.update(D.load_tunes())
        nid = T0["nid"]; first = [(i, np.median(T0["ref"][nid == i])) for i in np.unique(nid[nid >= 0]) if i < len(_T["_".join(k.split("_")[1:3])]["midi"])]; up = float(np.median([c / 100 + 69 - _T["_".join(k.split("_")[1:3])]["midi"][i] for i, c in first])); x = {}
        hc = np.array([h["cents"] for h in H]); rc = np.array([ref[int(np.argmax([min(b, h["off"]) - max(a0, h["on"]) for a0, b, _ in ref]))][2] for h in H]); up = int(round(up + float(np.median(hc - rc)) / 100))
        x["rules"] = extra(k, H, [True] * len(H), [n["beat"] * 4 for n in r["song"]], (rh["key_pc"], int(rh["mode"] == "minor")), up)
        for n in names:
            Z = answers(_M[n], H); A = [score(H, z[0], z[1], ref) for z in Z]; x[n] = extra(k, H, Z[0][1], Z[0][2], Z[0][3], up); q[n] = A[0]; q[n + "_best3"] = max(A); q["with_" + n + "_best3"] = max(q["close"], q["song"], A[0])
        res.append((k.split("_")[1], s, len(ref), q, x))
    return res
def table(L, scens):
    out = {}; rng = np.random.default_rng(0)
    for s in scens:
        q = [r for r in L if r[1] == s]; songs = sorted({r[0] for r in q}); N = {g: sum(r[2] for r in q if r[0] == g) for g in songs}; X = {m: {g: sum(r[3][m] for r in q if r[0] == g) for g in songs} for m in q[0][3]}; pick = rng.integers(0, len(songs), (2000, len(songs))); nn = np.array([N[g] for g in songs]); o = {m: round(float(sum(x.values()) / nn.sum()), 3) for m, x in X.items()}; base = np.array([X["song"][g] for g in songs]); b3 = np.array([X["rules_best3"][g] for g in songs]); diff = {}
        for m in X:
            if m in ("close", "clean", "song", "rules_best3"): continue
            d = np.array([X[m][g] for g in songs]) - (b3 if m.endswith("best3") else base); z = 100 * d[pick].sum(1) / nn[pick].sum(1); diff[m] = [round(float(100 * d.sum() / nn.sum()), 1), *np.round(np.percentile(z, [2.5, 97.5]), 1).tolist()]
        out[s] = dict(clips=len(q), songs=len(songs), right=o, points_over_rules=diff, key_scale_timing={m: [round(float(np.mean([r[4][m][j] for r in q])), 3) for j in range(3)] for m in q[0][4]})
    return out
if __name__ == "__main__":
    if sys.argv[1] != "dev": sys.exit("Only dev is allowed here.")
    names = sys.argv[2:]; songs = set(json.loads((OUT / "split.json").read_text())["dev"]); ks = sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")); ks = [k for k in ks if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01") and k.split("_")[1] in songs]
    with ProcessPoolExecutor(7) as ex: L = [r for q in ex.map(one, [(k, names, list(E.SCEN)) for k in ks], chunksize=2) for r in q]
    T = table(L, list(E.SCEN)); (OUT / f"dev_{'_'.join(names)}.json"[:120]).write_text(json.dumps(T, indent=1))
    for s, x in T.items(): print(s, x["clips"], "clips", x["songs"], "songs\n  ", x["right"], "\n   over rules", x["points_over_rules"], "\n   key, scale, lengths right", x["key_scale_timing"])
