"""The whole Hum Reader: do the three models together give better chords? Singer and songs both new. python tools/check_whole.py [beat_v2 [0,1,2]]: with seeds, all key and beat models of those seeds are averaged, as in the app
Goal = our own picker's chords for the written tune, in its true key and beat (as in check_chords). Score = share of the tune's time with the same chord."""
import json, pickle, sys
import numpy as np, torch
import reader_data as RD, train_beat as TB, train_key as TK, reader_labels as L
from bpdr_sts import beat_judge as B, key_judge as K, one_tune_data as D
from bpdr_sts.hum_tune import HumError, hum_notes, pick_chords, read_hum
from bpdr_sts.full_speed import full_speed; full_speed(); torch.set_num_threads(3); tag = sys.argv[1] if len(sys.argv) > 1 else "beat"; seeds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["0"]; RB = {r["k"]: r for r in pickle.loads((TB.OUT / "tunes.pkl").read_bytes())}; RK = {r["k"]: r for r in TK.prepare()}; dev = RD.songs("dev"); T4 = D.load_tunes(); res = []
def look(ch, b): i = np.clip((b // 4).astype(int), 0, len(ch) - 1); return np.array([c[2] for c in ch])[i], np.array([c[3] == "m" for c in ch])[i]
for f in range(6):
    Js, Qs = [], []
    for q in seeds:
        J = B.BeatJudge(); J.load_state_dict(torch.load(RD.R / f"results/reader/{tag}/judge_{f}{q}.pt", weights_only=False)["state"]); Js.append(J.eval()); Q = K.KeyJudge(); Q.load_state_dict(torch.load(TK.OUT / f"judge_{f}{q}.pt", weights_only=False)["state"]); Qs.append(Q.eval())
    for k, r in RK.items():
        s = k.split("_")[1]; b = RB[k]
        if k[:3] != RD.WHO[f] or not (int(s) % 6 == f or s in dev) or b["metre"] == 3: continue
        z = np.load(RD.OUT / f"{k}.npz"); T, tb = r["T"], b["tb"]; t = T4["_".join(k.split("_")[1:3])]; up = int(np.round(r["move"])); key = ((r["key"][0] + up) % 12, "minor" if r["key"][1] else "major"); goal = pick_chords([dict(beat=a / 4., beats=(o - a) / 4., midi=int(m) + up) for a, o, m in zip(t["on"], t["off"], t["midi"])], *key); grid = np.arange(T[0, 0], T[-1, 1], .02); gr, gm = look(goal, np.interp(grid, T[:, 0], tb)); gr = (gr + key[0]) % 12
        def score(notes, kh=None, bh=None):
            try: q = read_hum(notes, key_hint=kh, beat_hint=bh)
            except HumError: return 0.
            sec = 60 / q["tempo_bpm"]; first = notes[0]["on"] - q["versions"]["close"][0]["beat"] * sec; ky = (q["key_pc"], q["mode"]); cr, cm = look(pick_chords(q["versions"]["song"], *ky), np.maximum(0, (grid - first) / sec)); return float((((cr + ky[0]) % 12 == gr) & (cm == gm)).mean())
        for kind in ("real", "bad"):
            old = hum_notes(z["t"], z["f"], z["v"], z["e"]); new = r["notes"]
            if kind == "bad": new = TK.bad(r)["notes"]; old = TK.bad(dict(r, notes=old))["notes"] if len(old) > 2 else old
            F, G, A = B.views(new)
            with torch.no_grad(): one = torch.ones(1, len(new)); pb = np.mean([torch.softmax(J(torch.from_numpy(F)[None], torch.from_numpy(G)[None], one), 1)[0].numpy() for J in Js], 0); pk = np.mean([torch.softmax(Q(torch.from_numpy(K.views(new))[None], one), 1)[0].numpy() for Q in Qs], 0)
            i, sb, _ = B.together(pb, A, np.array([n["on"] for n in new])); kh = K.KEYS[int(pk.argmax())]; bh = tuple(A[i]); x = (np.array([n["on"] for n in new])); jt = int(np.argmin(b["q"] < b["q"].max())); true_b = tuple(b["A"][int(b["q"].argmax())])
            res.append(dict(k=k, song=s, kind=kind, sure_key=float(pk.max()), sure_beat=sb, key_right=bool(TK.label(r)[int(pk.argmax())] > 0), beat_right=bool(b["q"][i] >= .7), today=score(old), new_notes=score(new), with_key=score(new, kh), with_beat=score(new, None, bh), all=score(new, kh, bh), true_key_beat=score(new, key, true_b)))
u = sorted({r["song"] for r in res}); rng = np.random.default_rng(0); pick = rng.integers(0, len(u), (4000, len(u))); out = {}
for kind in ("real", "bad"):
    q = [r for r in res if r["kind"] == kind]; so = np.array([r["song"] for r in q]); C = np.array([(so == a).sum() for a in u]); M = ("today", "new_notes", "with_key", "with_beat", "all", "true_key_beat")
    def ci(a, b): d = np.array([r[b] - r[a] for r in q]); S = np.array([d[so == x].sum() for x in u]); return (100 * np.percentile(S[pick].sum(1) / C[pick].sum(1), [50, 2.5, 97.5])).round(1).tolist()
    p = np.array([min(r["sure_key"], r["sure_beat"]) for r in q]); al = np.array([r["all"] for r in q]); out[kind] = dict(hums=len(q), songs=len(set(so)), same_chord={m: round(100 * float(np.mean([r[m] for r in q])), 1) for m in M}, all_over_today=ci("today", "all"), beat_part=ci("new_notes", "with_beat"), key_part=ci("new_notes", "with_key"), when_sure={str(t): [int((p >= t).sum()), round(100 * float(al[p >= t].mean()) if (p >= t).any() else 0, 1), round(100 * float(al[p < t].mean()) if (p < t).any() else 0, 1)] for t in (.4, .5, .6, .7, .8)})
(RD.R / f"results/reader/whole_{tag}{chr(95) + chr(95).join(seeds) if seeds != ["0"] else str()}.json").write_text(json.dumps(dict(summary=out, rows=res), indent=0)); [print(k, a, b) for k, v in out.items() for a, b in v.items()]
