"""Hybrid: One Tune finds the key, the rule method finds the notes in that key. python tools/check_key_then_rules.py dev NAME

Compared with the rule method alone, on the dev songs. Intervals resample songs. This idea was found on the dev songs, so it still needs the one-time M02 test.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import check_one_tune as C
E = C.E; SC = list(E.SCEN)
def tune_shift(k, H, ref):
    from bpdr_sts import one_tune_data as D
    if not C._T: C._T.update(D.load_tunes())
    T = C._T["_".join(k.split("_")[1:3])]; z = np.load(E.H / f"analysis/{k}.ref.npz"); nid = z["nid"]; up = float(np.median([np.median(z["ref"][nid == i]) / 100 + 69 - T["midi"][i] for i in np.unique(nid[nid >= 0]) if i < len(T["midi"])])); hc = np.array([h["cents"] for h in H]); rc = np.array([ref[int(np.argmax([min(b, h["off"]) - max(a, h["on"]) for a, b, _ in ref]))][2] for h in H]); return T, int(round(up + float(np.median(hc - rc)) / 100))
def model_key(m, H):
    """(pitch class, mode name, how sure)"""
    import torch
    from bpdr_sts import one_tune as O
    on, off, c = (np.array([h[x] for h in H]) for x in ("on", "off", "cents")); t, p = O.features(on, off, c, O.HUM); p = np.concatenate([p, O.hints(c, on, off)], 1); T, P, q, pad = torch.from_numpy(t)[None], torch.from_numpy(p)[None], torch.tensor([O.HUM]), torch.zeros(1, len(H), dtype=torch.bool)
    with torch.no_grad(): pr = m.globals(m.encode(T, P, q, pad), pad, T, P, q)[0][0].softmax(-1).numpy()
    k = int(pr.argmax()); return int(k % 12 + O.middle(c) / 100 + 69) % 12, "minor" if k >= 12 else "major", float(pr.max())
def one(a):
    import torch; torch.set_num_threads(1)
    from bpdr_sts import one_tune as O, one_tune_data as D; from bpdr_sts.hum_tune import HumError, hum_notes, read_hum
    k, name = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); res = []
    if len(ref) < 4: return res
    if name not in C._M: C._M[name] = O.load(C.OUT / name / "best.pt")
    c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for si, s in enumerate(SC):
        c = c0 if E.SCEN[s] is None else E.degrade(t, c0, v, ref, E.SCEN[s], np.random.default_rng([339, si, *k.encode()])); H = hum_notes(t, 440. * 2 ** (np.nan_to_num(c) / 1200), v, en)
        try: r = read_hum(H)
        except HumError: continue
        mk = model_key(C._M[name], H); h = read_hum(H, mk[:2]); T, up = tune_shift(k, H, ref); kk, mo = D.tune_key(T["midi"], (T["off"] - T["on"]).astype(float)); true = (kk + up) % 12; rel = lambda a, b: (a + 3 * b) % 12; g = lambda key, mode: (int(true == key and mo == (mode == "minor")), int(rel(true, mo) == rel(key, mode == "minor"))); L = [n["midi"] for n in r["versions"]["song"]]; M = [n["midi"] for n in h["versions"]["song"]]; yes = [True] * len(H)
        best = lambda z: max(C.score(H, [n["midi"] for n in x], yes, ref) for x in z); R = r["versions"]
        # controls: (1) the answer key's own estimator on the rule notes, (2) the rules' second choice of key, (3) the exact policy for the app
        from bpdr_sts.hum_tune import same_tune
        dur = np.array([x["off"] - x["on"] for x in H]); tk = lambda x: (lambda a: (a[0], "minor" if a[1] else "major"))(D.tune_key(np.array([n["midi"] for n in x]), dur)); k1, k2 = tk(R["close"]), tk(R["song"])
                # next key: the most likely key with other notes (a major key and its relative minor share their notes). random: any other key.
        rk = r["keys_ranked"]; sc7 = lambda key, mode: rel(key, mode == "minor"); own = sc7(r["key_pc"], r["mode"]); nxt = next(q[:2] for q in rk if sc7(*q[:2]) != own); oth = [q[:2] for q in rk if sc7(*q[:2]) != own]; rnd = [read_hum(H, oth[i])["versions"]["song"] for i in np.random.default_rng([7, si, *k.encode()]).choice(len(oth), 4, replace=False)]; second = read_hum(H, nxt)["versions"]["song"]
        app3 = lambda z: [R["close"], R["song"], R["clean"] if same_tune(z, R["song"]) or same_tune(z, R["close"]) else z]
        res.append((k.split("_")[1], s, len(ref), dict(best3_app=best(app3(h["versions"]["song"])), best3_second_key_app=best(app3(second)), best3_random_key_app=float(np.mean([best(app3(z)) for z in rnd])), best4=best([*R.values(), h["versions"]["song"]]), rules=C.score(H, L, yes, ref), hybrid=C.score(H, M, yes, ref), best3_rules=best(R.values()), best3_new=best([R["close"], R["song"], h["versions"]["song"]])), dict(rules=g(r["key_pc"], r["mode"]), hybrid=g(*mk[:2]), label_on_close=g(*k1), label_on_song=g(*k2)), mk[2], r["key_probability"]))
    return res
def boot(q, num, den, rng):
    S = sorted({r[0] for r in q}); a = np.array([sum(num(r) for r in q if r[0] == s) for s in S], float); b = np.array([sum(den(r) for r in q if r[0] == s) for s in S], float); i = rng.integers(0, len(S), (4000, len(S))); z = 100 * a[i].sum(1) / b[i].sum(1); return [round(float(100 * a.sum() / b.sum()), 1), *np.round(np.percentile(z, [2.5, 97.5]), 1).tolist()]
def summary(L):
    rng = np.random.default_rng(0); out = {}
    for s in SC + ["all"]:
        q = [r for r in L if s in (r[1], "all")]; N = sum(r[2] for r in q); one_ = lambda r: 1
        out[s] = dict(clips=len(q), notes={m: round(100 * sum(r[3][m] for r in q) / N, 1) for m in q[0][3]}, notes_gain=boot(q, lambda r: r[3]["hybrid"] - r[3]["rules"], lambda r: r[2], rng), best3_gain=boot(q, lambda r: r[3]["best3_new"] - r[3]["best3_rules"], lambda r: r[2], rng), key={m: round(100 * float(np.mean([r[4][m][0] for r in q])), 1) for m in q[0][4]}, model_over_label_on_song=boot(q, lambda r: r[4]["hybrid"][0] - r[4]["label_on_song"][0], one_, rng), app3_over_rules=boot(q, lambda r: r[3]["best3_app"] - r[3]["best3_rules"], lambda r: r[2], rng), second_key_over_rules=boot(q, lambda r: r[3]["best3_second_key_app"] - r[3]["best3_rules"], lambda r: r[2], rng), second_over_random=boot(q, lambda r: r[3]["best3_second_key_app"] - r[3]["best3_random_key_app"], lambda r: r[2], rng), model_over_random=boot(q, lambda r: r[3]["best3_app"] - r[3]["best3_random_key_app"], lambda r: r[2], rng), app3_over_second_key=boot(q, lambda r: r[3]["best3_app"] - r[3]["best3_second_key_app"], lambda r: r[2], rng), key_gain=boot(q, lambda r: r[4]["hybrid"][0] - r[4]["rules"][0], one_, rng), scale={m: round(100 * float(np.mean([r[4][m][1] for r in q])), 1) for m in q[0][4]}, scale_over_label_on_song=boot(q, lambda r: r[4]["hybrid"][1] - r[4]["label_on_song"][1], one_, rng), scale_gain=boot(q, lambda r: r[4]["hybrid"][1] - r[4]["rules"][1], one_, rng))
    sure = {}
    for nm, j in (("model", 5), ("rules", 6)):
        for lo, hi in ((0, .4), (.4, .6), (.6, .8), (.8, 1.01)): q = [r for r in L if lo <= r[j] < hi]; sure[f"{nm} {lo}-{min(hi, 1)}"] = (len(q), round(100 * float(np.mean([r[4]["hybrid" if j == 5 else "rules"][0] for r in q])), 1) if q else None)
    for nm, j, w in (("model", 5, "hybrid"), ("rules", 6, "rules")): sure[f"{nm} 0.8-1 by condition"] = {s: (sum(r[j] >= .8 for r in L if r[1] == s), round(100 * float(np.mean([r[4][w][0] for r in L if r[1] == s and r[j] >= .8] or [0])), 1)) for s in SC}
    out["when it says it is this sure: (clips, key right %)"] = sure; return out
if __name__ == "__main__":
    if sys.argv[1] != "dev": sys.exit("Only dev is allowed here.")
    songs = set(json.loads((C.OUT / "split.json").read_text())["dev"]); ks = [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01") and k.split("_")[1] in songs]
    with ProcessPoolExecutor(8) as ex: L = [r for q in ex.map(one, [(k, sys.argv[2]) for k in ks], chunksize=2) for r in q]
    T = summary(L); (C.OUT / f"dev_key_then_rules_{sys.argv[2]}.json").write_text(json.dumps(T, indent=1)); [print(k, v) for k, v in T.items()]
