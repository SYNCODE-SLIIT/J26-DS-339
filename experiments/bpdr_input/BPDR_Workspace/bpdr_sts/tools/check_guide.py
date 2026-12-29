"""Does a starting chord and a count help, and what if people do not follow them? python tools/check_guide.py tune|dev

Uses real hums, with made-up guides: nobody has hummed to our click yet. A follower gets the hum's own key and beat, with a delay of .12 s (sd .08) and a tempo error of up to 4%.
A non-follower gets a random key, one of our three speeds, and a count that ends just before their first note.
tune: chooses KEY_DOUBT and BEAT_DOUBT on training songs. dev: scores the chosen values on the dev songs. Score: same chord as the true tune, % of time (see check_chords.py).
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import check_one_tune as C, check_key_then_rules as K
from check_chords import lookup
E = C.E; SC = ["as_recorded", "mild", "bad", "half_read"]; GRID = [(a, b) for a in (0., 2., 4., 6., 9., 30., 99.) for b in (0., .1, .2, .3, 9.)]
def one(a):
    from bpdr_sts import one_tune_data as D, hum_tune as T_
    k, grid_all = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); res = []
    if len(ref) < 4: return res
    nid = np.load(E.H / f"analysis/{k}.ref.npz")["nid"]; c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for si, s in enumerate(SC):
        c = c0 if E.SCEN[s] is None else E.degrade(t, c0, v, ref, E.SCEN[s], np.random.default_rng([339, list(E.SCEN).index(s), *k.encode()])); H = T_.hum_notes(t, 440. * 2 ** (np.nan_to_num(c) / 1200), v, en)
        try: r = T_.read_hum(H)
        except T_.HumError: continue
        T, up = K.tune_shift(k, H, ref); ids = [i for i in np.unique(nid[nid >= 0]) if i < len(T["midi"])]; at = np.array([np.flatnonzero(nid == i)[0] * .02 for i in ids]); end = max(np.flatnonzero(nid == i)[-1] * .02 + .02 for i in ids); tb = T["on"][ids] / 4.0
        if len(ids) < 4 or not (np.diff(at) > 0).all(): continue
        slope, start = np.polyfit(tb, at, 1); true_beat = lambda x: np.where(x < at[0], tb[0] + (x - at[0]) / slope, np.where(x > at[-1], tb[-1] + (x - at[-1]) / slope, np.interp(x, at, tb)))
        kk, mo = D.tune_key(T["midi"], (T["off"] - T["on"]).astype(float)); tk = (int(kk + up) % 12, "minor" if mo else "major"); goal = T_.pick_chords([dict(beat=b / 4.0, beats=(e - b) / 4.0, midi=int(m) + up) for b, e, m in zip(T["on"], T["off"], T["midi"])], *tk)
        grid = np.arange(at[0], end, .02); gr, gm = lookup(goal, true_beat(grid)); gr = (gr + tk[0]) % 12
        def score(r):
            sec = 60 / r["tempo_bpm"]; first = H[0]["on"] - r["versions"]["close"][0]["beat"] * sec; key = (r["key_pc"], r["mode"]); cr, cm = lookup(T_.pick_chords(r["versions"]["song"], *key), np.maximum(0, (grid - first) / sec)); return float((((cr + key[0]) % 12 == gr) & (cm == gm)).mean())
        rng = np.random.default_rng([11, si, *k.encode()]); late = rng.normal(.12, .08); good = dict(tempo_bpm=60 / slope * rng.uniform(.96, 1.04), first_beat_s=float(start - late)); x = [(int(i % 12), "minor" if i > 11 else "major") for i in rng.permutation(24)]; bad_key = next(q for q in x if q != tk); bad = dict(tempo_bpm=float(rng.choice([75, 95, 120])), first_beat_s=float(H[0]["on"] - late))
        G = dict(both=dict(good, key_pc=tk[0], mode=tk[1]), chord_only=dict(bad, key_pc=tk[0], mode=tk[1]), click_only=dict(good, key_pc=bad_key[0], mode=bad_key[1]), neither=dict(bad, key_pc=bad_key[0], mode=bad_key[1])); q = {"guess": score(r)}; fo = {}
        for g, z in G.items():
            for kd, bd in ((99., 9.), (99., -9.), (-99., 9.), (-99., -9.)):
                T_.KEY_DOUBT, T_.BEAT_DOUBT, old = kd, bd, (T_.KEY_DOUBT, T_.BEAT_DOUBT); y = T_.read_hum(H, guide=z); T_.KEY_DOUBT, T_.BEAT_DOUBT = old; q[(g, kd > 0, bd > 0)] = score(y)
            fo[g] = (y["followed"]["key_gap"], y["followed"]["beat_gap"])
        res.append((k.split("_")[1], s, q, fo))
    return res
if __name__ == "__main__":
    part = {"tune": "train", "dev": "dev"}[sys.argv[1]]; songs = set(json.loads((C.OUT / "split.json").read_text())[part]); ks = [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01") and k.split("_")[1] in songs]
    if part == "train": ks = ks[::max(1, len(ks) // 40)]
    with ProcessPoolExecutor(8) as ex: L = [r for q in ex.map(one, [(k, part == "train") for k in ks], chunksize=1) for r in q]
    def policy(kd, bd, tag):
        for r in L:
            for g, (a, b) in r[3].items(): r[2][(g, tag)] = r[2][(g, a <= kd, b <= bd)]
    from bpdr_sts import hum_tune as T_
    policy(99., 9., "always"); policy(T_.KEY_DOUBT, T_.BEAT_DOUBT, "app"); [policy(a, b, (a, b)) for a, b in GRID]
    who = ["both", "chord_only", "click_only", "neither"]; mean = lambda m, q: round(100 * float(np.mean([r[2][m] for r in q])), 1); print(len(ks), "clips", len(L), "readings, guess", mean("guess", L))
    if part == "train":
        rows = [((kd, bd), [mean((g, (kd, bd)), L) for g in who]) for kd, bd in GRID]; [print(a, b, "mean", round(np.mean(b), 2)) for a, b in sorted(rows, key=lambda x: -np.mean(x[1]))]
    else:
        rng = np.random.default_rng(0); out = {}
        for s in SC + ["all"]:
            q = [r for r in L if s in (r[1], "all")]; out[s] = dict(guess=mean("guess", q), **{g: dict(app=mean((g, "app"), q), always=mean((g, "always"), q), app_over_guess=K.boot(q, lambda r: r[2][(g, "app")] - r[2]["guess"], lambda r: 1, rng), said_followed=[round(100 * float(np.mean([r[3][g][j] <= (T_.KEY_DOUBT, T_.BEAT_DOUBT)[j] for r in q]))) for j in (0, 1)]) for g in who}); print(s, "guess", out[s]["guess"], *[f"\n   {g} {out[s][g]}" for g in who])
        (E.ROOT if hasattr(E, "ROOT") else C.R).joinpath("results/hum_tune/guide_dev.json").write_text(json.dumps(out, indent=1, default=float))
