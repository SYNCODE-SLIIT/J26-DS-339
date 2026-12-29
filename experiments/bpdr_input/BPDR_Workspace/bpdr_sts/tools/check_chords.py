"""Does Component 1's output lead to the right chords? Uses only our own chord picker (hum_tune.pick_chords), no teammate's code. python tools/check_chords.py dev NAME

Fixed before any result was seen:
- Target: the picker's chords for the true tune, in its true key and beat. This is a consistency test, not a test against chords written by a musician.
- Main score: share of the tune's time with the same chord (root and major/minor). Second score: share of true-tune note time that fits the chosen chord; it needs no key label.
- Question 1, key from: rules (now in the app), simple (tune_key on the rules' notes, no training), model (One Tune), random (a control).
- Question 2, rules with one thing replaced by the truth: key, notes or beat. This shows what is worth improving.
- Added after the first results: bar_start_true, key_and_beat_true (the most a starting chord and a click could give) and the two checks of the test itself.
- Dev songs only; 95% intervals resample songs. A difference counts only when its interval leaves out zero.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import check_one_tune as C, check_key_then_rules as K
E = C.E; SC = list(E.SCEN); SHOW = "--show" in sys.argv
def lookup(ch, beats):
    i = np.clip((beats // 4).astype(int), 0, len(ch) - 1); return np.array([c[2] for c in ch])[i], np.array([c[3] == "m" for c in ch])[i]
def one(a):
    import torch; torch.set_num_threads(1)
    from bpdr_sts import one_tune as O, one_tune_data as D; from bpdr_sts.hum_tune import HumError, hum_notes, pick_chords, read_hum
    k, name = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); res = []
    if len(ref) < 4: return res
    if name not in C._M: C._M[name] = O.load(C.OUT / name / "best.pt")
    nid = np.load(E.H / f"analysis/{k}.ref.npz")["nid"]; c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for si, s in enumerate(SC):
        c = c0 if E.SCEN[s] is None else E.degrade(t, c0, v, ref, E.SCEN[s], np.random.default_rng([339, si, *k.encode()])); H = hum_notes(t, 440. * 2 ** (np.nan_to_num(c) / 1200), v, en)
        try: r = read_hum(H)
        except HumError: continue
        T, up = K.tune_shift(k, H, ref); ids = [i for i in np.unique(nid[nid >= 0]) if i < len(T["midi"])]; at = np.array([np.flatnonzero(nid == i)[0] * .02 for i in ids]); end = np.array([np.flatnonzero(nid == i)[-1] * .02 + .02 for i in ids]); tb = T["on"][ids] / 4.0
        if len(ids) < 4 or not (np.diff(at) > 0).all(): continue
        slope = 1 / max(.05, np.median(np.diff(at) / np.maximum(np.diff(tb), 1e-6))); true_beat = lambda x: np.where(x < at[0], tb[0] + (x - at[0]) * slope, np.where(x > at[-1], tb[-1] + (x - at[-1]) * slope, np.interp(x, at, tb)))
        kk, mo = D.tune_key(T["midi"], (T["off"] - T["on"]).astype(float)); tk = (int(kk + up) % 12, "minor" if mo else "major"); goal = pick_chords([dict(beat=b / 4.0, beats=(e - b) / 4.0, midi=int(m) + up) for b, e, m in zip(T["on"], T["off"], T["midi"])], *tk)
        grid = np.arange(at[0], end[-1], .02); gr, gm = lookup(goal, true_beat(grid)); gr = (gr + tk[0]) % 12; note = np.full(len(grid), -1); [note.__setitem__((grid >= p) & (grid < q), (T["midi"][i] + up) % 12) for i, p, q in zip(ids, at, end)]
        on, off = (np.array([h[x] for h in H]) for x in ("on", "off")); sec = 60 / r["tempo_bpm"]; first = on[0] - r["versions"]["close"][0]["beat"] * sec; rule_beat = lambda x: np.maximum(0, (x - first) / sec)
        def score(notes, key, beat=rule_beat):
            ch = pick_chords(notes, *key); cr, cm = lookup(ch, beat(grid)); cr = (cr + key[0]) % 12; iv = (note - cr) % 12; fit = np.where(cm, np.isin(iv, (0, 3, 7)), np.isin(iv, (0, 4, 7)))[note >= 0]; return float(((cr == gr) & (cm == gm)).mean()), float(fit.mean())
        song = r["versions"]["song"]; own = (r["key_pc"], r["mode"]); dur = off - on; a = D.tune_key(np.array([n["midi"] for n in song]), dur); ks = dict(simple=(int(a[0]), "minor" if a[1] else "major"), model=K.model_key(C._M[name], H)[:2], key_true=tk); q = dict(rules=score(song, own))
        for m, key in ks.items(): q[m] = score(read_hum(H, key)["versions"]["song"], key)
        rnd = [score(read_hum(H, x)["versions"]["song"], x) for x in [(int(z % 12), "minor" if z > 11 else "major") for z in np.random.default_rng([5, si, *k.encode()]).choice(24, 3, replace=False)]]; q["random"] = tuple(np.mean(rnd, 0).tolist())
        who = [int(np.argmax([min(e, h["off"]) - max(b, h["on"]) for b, e in zip(at, end)])) for h in H]; right = [dict(n, midi=int(T["midi"][ids[w]]) + up) for n, w in zip(song, who)]; q["notes_true"] = score(right, own)
        b0, b1 = np.round(true_beat(on) * 4) / 4, np.round(true_beat(off) * 4) / 4;      # on the grid: 1.98 must count as beat 2
        move = max(0.0, 4 * np.ceil(-min(b0.min(), true_beat(grid[:1])[0]) / 4)); tn = lambda N: [dict(n, beat=float(x + move), beats=float(max(.1, y - x))) for n, x, y in zip(N, b0, b1)]; tb2 = lambda x: true_beat(x) + move
        q["beat_true"] = score(tn(song), own, tb2); q["notes_and_key_true"] = score(right, tk); q["key_and_beat_true"] = score(tn(read_hum(H, tk)["versions"]["song"]), tk, tb2); q["all_true"] = score(tn(right), tk, tb2); z = np.exp(2j * np.pi * (true_beat(grid) - rule_beat(grid)) / 4).mean(); sh = int(np.round(np.angle(z) * 2 / np.pi)) % 4; q["bar_start_true"] = score([dict(n, beat=n["beat"] + sh) for n in song], own, lambda x: rule_beat(x) + sh)      # same speed, bar line moved by whole beats to where it belongs
        info = (float(np.polyfit(rule_beat(at), tb, 1)[0]), sh, bool(r["beat_guessed"])); q["true_tune_check"] = score([dict(beat=b / 4.0, beats=(e - b) / 4.0, midi=int(m) + up) for b, e, m in zip(T["on"], T["off"], T["midi"])], tk, true_beat); heard = [dict(beat=T["on"][i] / 4.0, beats=(T["off"][i] - T["on"][i]) / 4.0, midi=int(T["midi"][i]) + up) for i in ids]; q["heard_part_check"] = score(heard, tk, true_beat)
        res.append((k.split("_")[1], s, q, info))
        if SHOW and s == "as_recorded" and q["all_true"][0] < .6: print(k, "tune notes", len(T["midi"]), "heard", len(ids), "slots", len(H), "first beat", tb[0], "move", move, "all true", round(q["all_true"][0], 2), "heard", round(q["heard_part_check"][0], 2), "| goal", [(c[2], c[3]) for c in goal], "| got", [(c[2], c[3]) for c in pick_chords(tn(right), *tk)], flush=True)
    return res
if __name__ == "__main__":
    if sys.argv[1] != "dev": sys.exit("Only dev is allowed here.")
    songs = set(json.loads((C.OUT / "split.json").read_text())["dev"]); ks = [k for k in sorted(p.name[:-8] for p in (E.H / "analysis").glob("*.ref.npz")) if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01") and k.split("_")[1] in songs]
    with ProcessPoolExecutor(8) as ex: L = [r for q in ex.map(one, [(k, sys.argv[2]) for k in ks], chunksize=2) for r in q]
    rng = np.random.default_rng(0); out = {}
    for s in SC + ["all"]:
        q = [r for r in L if s in (r[1], "all")]; M = list(q[0][2]); out[s] = dict(clips=len(q), same_chord={m: round(100 * float(np.mean([r[2][m][0] for r in q])), 1) for m in M}, tune_fits_chord={m: round(100 * float(np.mean([r[2][m][1] for r in q])), 1) for m in M},
            same_chord_over_rules={m: K.boot(q, lambda r: r[2][m][0] - r[2]["rules"][0], lambda r: 1, rng) for m in M[1:]}, fit_over_rules={m: K.boot(q, lambda r: r[2][m][1] - r[2]["rules"][1], lambda r: 1, rng) for m in M[1:]}, model_over_simple=[K.boot(q, lambda r: r[2]["model"][j] - r[2]["simple"][j], lambda r: 1, rng) for j in (0, 1)])
    for s in SC:                                                       # true beats per guessed beat: 1 = right speed, .5 = guessed twice as fast, 2 = half as fast
        q = [r for r in L if r[1] == s]; near = lambda x, y: abs(np.log2(max(x, 1e-3) / y)) < .12; sp = [next((n for n, y in (("right", 1), ("double", .5), ("half", 2)) if near(r[3][0], y)), "other") for r in q]
        out[s]["speed"] = {n: dict(clips=sp.count(n), bar_start_right=sum(r[3][1] == 0 for r, x in zip(q, sp) if x == n), same_chord=round(100 * float(np.mean([r[2]["rules"][0] for r, x in zip(q, sp) if x == n] or [0])), 1)) for n in ("right", "double", "half", "other")}
    (C.OUT / f"dev_chords_{sys.argv[2]}.json").write_text(json.dumps(out, indent=1, default=float)); [print(s, x["clips"], *[f"\n   {a} {b}" for a, b in x.items() if a != "clips" and (s in ("all", "as_recorded") or "over" not in a)]) for s, x in out.items()]
