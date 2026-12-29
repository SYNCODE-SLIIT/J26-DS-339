"""Gate: could knowing which notes are wrong give better chords at all? Uses the true labels, training songs only. python tools/gate_confidence_chords.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import evidence_notes as N, check_one_tune as C, check_key_then_rules as K
E = C.E; SC = ["as_recorded", "mild", "bad"]
def lookup(ch, beats):
    i = np.clip((beats // 4).astype(int), 0, len(ch) - 1); return np.array([c[2] for c in ch])[i], np.array([c[3] == "m" for c in ch])[i]
def one(a):
    from bpdr_sts.full_speed import full_speed; full_speed()
    from bpdr_sts import one_tune_data as D; from bpdr_sts.hum_tune import HumError, hum_notes, pick_chords, read_hum
    k, name = a; t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); res = []
    if len(ref) < 4: return res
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
        song = r["versions"]["song"]; own = (r["key_pc"], r["mode"]); dur = off - on; a = D.tune_key(np.array([n["midi"] for n in song]), dur); ks = dict(simple=(int(a[0]), "minor" if a[1] else "major"), key_true=tk); q = dict(rules=score(song, own))
        e = np.array([min((abs(100 * (n["midi"] - 69) - p) for x, y, p in ref if min(y, h["off"]) > max(x, h["on"])), default=np.nan) for n, h in zip(song, H)]); shift = 0; ok = np.isfinite(e) & (e < 50); known = np.isfinite(e)
        if ok.sum() < 3: continue
        def without(keep):                                             # the same steps, but these notes do not count for the key or the chords
            m = np.array([h["cents"] for h in H]); from bpdr_sts.note_repair import decode_notes; d = decode_notes(m[keep], dur[keep], onsets_s=on[keep]); key = (int(d["key_pc"]), d["key_mode"]); return score([n for n, u in zip(read_hum(H, key)["versions"]["song"], keep) if u], key)
        q["perfect confidence"] = without(ok | ~known); rng = np.random.default_rng([3, si, *k.encode()]); n_bad = int((known & ~ok).sum()); z = np.ones(len(H), bool); z[rng.choice(len(H), min(n_bad, len(H) - 3), replace=False)] = False; q["random, same number"] = without(z); q["key_true"] = score(read_hum(H, tk)["versions"]["song"], tk)
        res.append((k.split("_")[1], s, q, float(ok[known].mean())))
    return res
if __name__ == "__main__":
    ks = N.clips("train")[::2]
    with ProcessPoolExecutor(5) as ex: L = [r for q in ex.map(one, [(k, "") for k in ks], chunksize=3) for r in q]
    rng = np.random.default_rng(0); out = {}
    for s in SC + ["all"]:
        q = [r for r in L if s in (r[1], "all")]; M = list(q[0][2]); out[s] = dict(hums=len(q), notes_right=round(float(np.mean([r[3] for r in q])), 2), same_chord={m: round(100 * float(np.mean([r[2][m][0] for r in q])), 1) for m in M}, over_rules={m: K.boot(q, lambda r: r[2][m][0] - r[2]["rules"][0], lambda r: 1, rng) for m in M[1:]}); print(s, out[s])
    (N.OUT / "gate_confidence_chords.json").write_text(json.dumps(out, indent=1, default=float))
