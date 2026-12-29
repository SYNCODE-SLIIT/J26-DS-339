"""Where does One Tune lose notes? Tries other ways to read the same trained model, on the dev songs. python tools/probe_one_tune.py NAME"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import check_one_tune as C
E = C.E; SC = ["as_recorded", "mild", "bad", "half_read"]
def one(a):
    import torch; torch.set_num_threads(1)
    from bpdr_sts import one_tune as O; from bpdr_sts.hum_tune import HumError, hum_notes, read_hum
    k, name = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); res = []
    if len(ref) < 4: return res
    m = C._M.setdefault(name, None) or O.load(C.OUT / name / "best.pt"); C._M[name] = m; c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for s in SC:
        c = c0 if E.SCEN[s] is None else E.degrade(t, c0, v, ref, E.SCEN[s], np.random.default_rng([339, list(E.SCEN).index(s), *k.encode()])); H = hum_notes(t, 440. * 2 ** (np.nan_to_num(c) / 1200), v, en)
        try: r = read_hum(H)["versions"]
        except HumError: continue
        on, off, ce = (np.array([h[x] for h in H]) for x in ("on", "off", "cents")); T, P = O.features(on, off, ce, 1); P = np.concatenate([P, O.hints(ce, on, off)], 1); mid = O.middle(ce) / 100 + 69; n = len(H); yes = np.ones(n, bool); sc = lambda x, u=yes: C.score(H, np.asarray(x, float), u, ref); q = dict(rule_song=sc([x["midi"] for x in r["song"]]), rule_clean=sc([x["midi"] for x in r["clean"]]))
        g = O.write(m, T, P, 1)[0]; raw = g["note"] + mid; j = raw.copy(); last = 0
        for i in range(n):
            if g["act"][i] == O.JOIN: j[i] = j[last]
            elif g["act"][i] == O.KEEP: last = i
        q["as_now"] = sc(j, g["act"] != O.DROP); q["never_drop"] = sc(j); q["never_drop_or_join"] = sc(raw)
        with torch.no_grad():
            tt, pp, cc, pad = torch.from_numpy(T)[None], torch.from_numpy(P)[None], torch.tensor([1]), torch.zeros(1, n, dtype=torch.bool); h = m.encode(tt, pp, cc, pad); fg = m.first_guess(h, pp, cc)[0].log_softmax(-1).numpy()
        q["first_guess"] = sc(fg.argmax(1) - O.HALF + mid)
        S = O.write(m, T, P, 1, 16, .8, seed=1); w = np.exp(np.array([x["logp"] for x in S]) - max(x["logp"] for x in S)); q["best_of_16_by_own_score"] = sc(max(S + [g], key=lambda x: x["logp"])["note"] + mid); V = np.zeros((n, O.NP)); [np.add.at(V, (np.arange(n), x["note"] + O.HALF), 1) for x in S]; q["vote_of_16"] = sc(V.argmax(1) - O.HALF + mid)
        q["perfect_choice_rule_or_first"] = max(q["rule_song"], q["first_guess"]); res.append((k.split("_")[1], s, len(ref), q, int((g["act"] == O.DROP).sum()), int((g["act"] == O.JOIN).sum()), n))
    return res
if __name__ == "__main__":
    songs = set(json.loads((C.OUT / "split.json").read_text())["dev"]); ks = [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] != "M02" and k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01") and k.split("_")[1] in songs]
    with ProcessPoolExecutor(9) as ex: L = [r for q in ex.map(one, [(k, sys.argv[1]) for k in ks], chunksize=2) for r in q]
    print("%-32s" % "", *("%12s" % s for s in SC))
    for m in L[0][3]: print("%-32s" % m, *("%12.3f" % (sum(r[3][m] for r in L if r[1] == s) / sum(r[2] for r in L if r[1] == s)) for s in SC))
    print("dropped / joined / slots", [(s, sum(r[4] for r in L if r[1] == s), sum(r[5] for r in L if r[1] == s), sum(r[6] for r in L if r[1] == s)) for s in SC])
