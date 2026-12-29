"""What kind of beat mistakes are made, and where do the lost chord points come from? python tools/check_beat_errors.py [beat|beat_v2]"""
import collections, json, pickle, sys
import numpy as np
import reader_data as RD, train_key as TK
from bpdr_sts import beat_judge as B, key_judge as K, one_tune_data as D
from bpdr_sts.hum_tune import HumError, pick_chords, read_hum
tag = sys.argv[1] if len(sys.argv) > 1 else "beat"; RB = {r["k"]: r for r in pickle.loads((RD.R / "results/reader/beat/tunes.pkl").read_bytes())}
for r in RB.values(): r.pop("F", None)
RK = {r["k"]: r for r in TK.prepare()}; T4 = D.load_tunes(); dev = RD.songs("dev"); O = []
KC = {r["k"]: int(r["chance"].argmax()) for f in range(6) for r in pickle.loads((TK.OUT / f"test_{f}0.pkl").read_bytes()) if r["kind"] == "real"}
def look(ch, b): i = np.clip((b // 4).astype(int), 0, len(ch) - 1); return np.array([c[2] for c in ch])[i], np.array([c[3] == "m" for c in ch])[i]
for f in range(6):
    for t in pickle.loads((RD.R / f"results/reader/{tag}/test_{f}0.pkl").read_bytes()):
        b = RB[t["k"]]; r = RK.get(t["k"])
        if r is None or t["k"] not in KC: continue
        n = r["notes"]; on = np.array([x["on"] for x in n]); A = b["A"]; i, sure, _ = B.together(t["chance"], A, on); j = int(b["q"].argmax())
        if b["q"][i] >= .7: kind = "right"
        elif b["q"][j] < .7: kind = "right one not in the list"
        else:
            ra = np.log2(A[i][0] / A[j][0])
            if abs(ra) > .12: kind = "half or double speed" if abs(abs(ra) - 1) < .12 else "other speed"
            else: d = np.median((((on - A[i][1]) * A[i][0] - (on - A[j][1]) * A[j][0]) / 60 + 2) % 4 - 2); kind = "2 beats off" if abs(abs(d) - 2) < .5 else "1 beat off" if abs(abs(d) - 1) <= .5 else "less than half a beat off"
        T, w = r["T"], T4["_".join(t["k"].split("_")[1:3])]; up = int(np.round(r["move"])); key = ((r["key"][0] + up) % 12, "minor" if r["key"][1] else "major"); goal = pick_chords([dict(beat=a / 4., beats=(o - a) / 4., midi=int(m) + up) for a, o, m in zip(w["on"], w["off"], w["midi"])], *key); grid = np.arange(T[0, 0], T[-1, 1], .02); gr, gm = look(goal, np.interp(grid, T[:, 0], b["tb"])); gr = (gr + key[0]) % 12
        def score(kh, bh):
            try: q = read_hum(n, key_hint=kh, beat_hint=tuple(bh))
            except HumError: return 0.
            s = 60 / q["tempo_bpm"]; first = on[0] - q["versions"]["close"][0]["beat"] * s; ky = (q["key_pc"], q["mode"]); cr, cm = look(pick_chords(q["versions"]["song"], *ky), np.maximum(0, (grid - first) / s)); return float((((cr + ky[0]) % 12 == gr) & (cm == gm)).mean())
        jk = K.KEYS[KC[t["k"]]]; O.append(dict(k=t["k"], kind=kind, sure=sure, one=abs(b["tb"][0] % 4) < .1, dev=t["k"].split("_")[1] in dev, all=score(jk, A[i]), true_key=score(key, A[i]), true_beat=score(jk, A[j]), both=score(key, A[j])))
show = lambda q: f"{len(q):4d}  " + "  ".join(f"{a} {100 * c / max(1, len(q)):.0f}%" for a, c in collections.Counter(o["kind"] for o in q).most_common()); print("all            ", show(O)); print("starts on 1    ", show([o for o in O if o["one"]])); print("does not       ", show([o for o in O if not o["one"]])); print("90% sure       ", show([o for o in O if o["sure"] >= .9]))
for nm, q in (("all", O), ("song new for note finder too", [o for o in O if o["dev"]]), ("other", [o for o in O if not o["dev"]])): print("chords", nm, len(q), {m: round(100 * float(np.mean([o[m] for o in q])), 1) for m in ("all", "true_key", "true_beat", "both")})
(RD.R / f"results/reader/beat_errors_{tag}.json").write_text(json.dumps(O, default=float))
