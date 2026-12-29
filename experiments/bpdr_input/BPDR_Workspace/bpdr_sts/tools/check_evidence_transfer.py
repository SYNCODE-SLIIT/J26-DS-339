"""Is a second design worth it? Rules in PLAN.md, written before this ran. No training. python tools/check_evidence_transfer.py
Real hums from the set-aside training songs, with pitch damage and timing damage added separately (0, half, full)."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import evidence_notes as N, check_one_tune as C1, check_key_then_rules as K
from evidence_gate import fit, local
from bpdr_sts.hum_tune import _beat
E = N.E; LV = (0, .5, 1)

def slower(t, c, v, en, ref, lv, rng):
    """stretch or squeeze every note by its own random amount; pitch is not touched. Returns curves and a way back to the old times."""
    old = np.unique(np.r_[t[0], [a for a, _, _ in ref], t[-1] + .01]); f = np.clip(np.exp(rng.normal(0, .6 * lv, len(old) - 1)), .35, 2.5); new = np.r_[0, np.cumsum(np.diff(old) * f)]; g = np.arange(0, new[-1], np.median(np.diff(t))); i = np.clip(np.searchsorted(t, np.interp(g, new, old)), 0, len(t) - 1); return g, c[i], v[i], en[i], lambda x: np.interp(x, new, old)

def one(k):
    from bpdr_sts.hum_tune import HumError, hum_notes, read_hum
    t, f, v, en = E.f0_of(k); ref, _ = E.ref_notes(k); out = []
    if len(ref) < 6: return out
    end = max(b for _, b, _ in ref) + .3; u = t <= end; t, f, v, en = t[u], f[u], v[u], en[u]; c0 = np.where(v, 1200 * np.log2(np.where(v, f, 440.) / 440.), np.nan)
    for a in LV:
        for b in LV:
            c = E.degrade(t, c0, v, ref, tuple(x * a for x in (75, 80, 30, 120, 120)) + (1.0,), np.random.default_rng([8, *k.encode()])); g, y, w, e, back = slower(t, c, v, en, ref, b, np.random.default_rng([9, *k.encode()])); H = hum_notes(g, 440. * 2 ** (np.nan_to_num(y) / 1200), w, e)
            try: r = read_hum(H)
            except HumError: continue
            O = [dict(h, on=float(back(h["on"])), off=float(back(h["off"]))) for h in H]; T, up = K.tune_shift(k, O, ref); ok, _, beat = C1.extra(k, O, [True] * len(H), [n["beat"] * 4 for n in r["versions"]["song"]], (r["key_pc"], int(r["mode"] == "minor")), up)
            m = np.array([h["cents"] for h in H]); L = np.array([h["off"] - h["on"] for h in H]); on = np.array([h["on"] for h in H]); z = np.exp(2j * np.pi * m / 100); p = np.clip(r["key_probability"], 1e-4, 1 - 1e-4); io = np.diff(on); G = np.arange(0, g[-1], .02); i = np.clip(np.searchsorted(g, G), 0, len(g) - 1); cc, vv, ee = np.where(w[i], y[i], np.nan), w[i], e[i]
            ten = [q for q in (local(cc, vv, ee, s) for s in range(25, len(G), 25)) if q is not None]
            fit_b = (_beat.guess_beat([dict(onset_s=x, duration_s=q) for x, q in zip(on, L)]) or {"fit": 0.0})["fit"]; d = np.abs(cc[5:] - cc[:-5]); d = d[np.isfinite(d)]
            keyx = [np.log(p / (1 - p)), abs((z * L).sum() / L.sum()), np.mean(d < 30), np.log(np.median(d) + 1), np.log(len(H)), np.log(np.median(L)), np.log(p) - np.log(r["keys_ranked"][1][2] + 1e-9)]; beatx = [fit_b, np.log(len(H)), np.log(np.median(L)), np.log(np.median(io) + .02), np.std(np.log(io + .02))]
            out.append(dict(clip=k, song=k.split("_")[1], a=a, b=b, key=int(ok), beat=int(beat >= .6), share=beat, keyx=keyx, beatx=beatx, ten=np.mean(ten, 0) if ten else np.zeros(10), x=(cc, vv, ee)))
    return out

if __name__ == "__main__":
    import torch
    from bpdr_sts.evidence_model import EvidenceModel, inputs, pooled
    from train_evidence import pack
    songs = np.random.default_rng(11).permutation(sorted({r["song"] for r in N.load("train", ())})); aside = set(songs[:len(songs) // 6]); ks = [k for k in N.clips("train") if k.split("_")[1] in aside]
    with ProcessPoolExecutor(9) as ex: R = [r for q in ex.map(one, ks) for r in q]
    X, P = pack([inputs(*r["x"]) for r in R]); EV = {}
    for a in "ABC":
        for s in range(3):
            M = EvidenceModel(); M.load_state_dict(torch.load(N.OUT / f"model_{a}{s}.pt", weights_only=False)["state"]); M.eval()
            with torch.no_grad(): EV[f"{a}{s}"] = np.concatenate([pooled(M(X[i:i + 32], P[i:i + 32])[1], P[i:i + 32]).numpy() for i in range(0, len(R), 32)])
    at = {(r["clip"], r["a"], r["b"]): i for i, r in enumerate(R)}; full = [k for k in ks if all((k, a, b) in at for a in LV for b in LV)]; g = lambda e, a, b: e[[at[k, a, b] for k in full]]; res = dict(songs=len(aside), hums=len(full), rows=len(R), separate={}, useful={})
    for n, e in EV.items():
        dp, dt = g(e, 0, 0) - g(e, 1, 0), g(e, 0, 0) - g(e, 0, 1); res["separate"][n] = dict(pitch_falls=round(float(np.mean(dp[:, 0] > 0)), 2), timing_falls=round(float(np.mean(dt[:, 1] > 0)), 2), pitch_leak=round(float(np.abs(dt[:, 0]).mean() / np.abs(dp[:, 0]).mean()), 2), timing_leak=round(float(np.abs(dp[:, 1]).mean() / np.abs(dt[:, 1]).mean()), 2))
    song = np.array([r["song"] for r in R]); u = sorted(aside); fo = np.array([u.index(q) % 5 for q in song]); pick = np.random.default_rng(6).integers(0, len(u), (4000, len(u))); T10 = np.array([r["ten"] for r in R])
    for what, col, sx in (("key", 0, "keyx"), ("beat", 1, "beatx")):
        y = np.array([r[what] for r in R], float); S = np.array([r[sx] for r in R]); F = {"simple": [S], "ten numbers": [np.c_[S, T10]], **{a: [np.c_[S, EV[f"{a}{s}"][:, col]] for s in range(3)] for a in "ABC"}}; B = {}
        for n, As in F.items():
            B[n] = np.zeros(len(y))
            for A in As:
                q = np.zeros(len(y))
                for h in range(5): q[fo == h] = fit(A[fo != h], y[fo != h], .02)(A[fo == h])
                B[n] += (q - y) ** 2 / len(As)
        c = np.array([(song == q).sum() for q in u]); G = lambda a, b: np.percentile(np.array([(B[a] - B[b])[song == q].sum() for q in u])[pick].sum(1) / c[pick].sum(1), [50, 2.5, 97.5]).round(4).tolist()
        res["useful"][what] = dict(right=round(float(y.mean()), 2), right_by_damage={f"pitch {a} timing {b}": round(float(np.mean([r[what] for r in R if r["a"] == a and r["b"] == b])), 2) for a in LV for b in LV}, brier={n: round(float(v.mean()), 4) for n, v in B.items()}, C_better_than_simple=G("simple", "C"), C_better_than_ten=G("ten numbers", "C"), C_better_than_B=G("B", "C"), ten_better_than_simple=G("simple", "ten numbers"))
    s = res["separate"]; res["passed"] = dict(separate=all(s[f"C{i}"]["pitch_falls"] >= .8 and s[f"C{i}"]["timing_falls"] >= .8 and s[f"C{i}"]["pitch_leak"] < .5 and s[f"C{i}"]["timing_leak"] < .5 for i in range(3)), useful={w: v["C_better_than_simple"][1] > 0 and v["brier"]["C"] <= v["brier"]["ten numbers"] for w, v in res["useful"].items()}); (N.OUT / "second_design_check.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict): print(k); [print("  ", a, b) for a, b in v.items()]
        else: print(k, v)
