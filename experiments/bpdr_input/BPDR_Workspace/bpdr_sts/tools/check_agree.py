"""Do the sung notes agree with the key, chords and band? And does the trained reader still win against what the app really uses (rules told the Key Judge's key)?
Dev songs, person and song new to the note reader (fold results). python tools/check_agree.py  -> results/reader/one_try/agree.json"""
import json, pickle
import numpy as np
from bpdr_sts.full_speed import full_speed; full_speed()
import reader_data as RD, train_key as TK, one_try_reader as OT, teacher_small as TS
from bpdr_sts import reader_app as A, meant_notes as MN
from bpdr_sts.hum_tune import MAJOR, MINOR, Q, pick_chords, read_hum

def agree(midi, tune, kpc, mode):
    ch = pick_chords([dict(n, midi=int(m)) for n, m in zip(tune, midi)], kpc, mode); sc = {(kpc + s) % 12 for s in (MAJOR if mode == "major" else MINOR)}; ok = []
    for n, m in zip(tune, midi):
        if n["beats"] >= 1 or n["beat"] % 2 < .1: c = ch[min(int(max(0, n["beat"]) // 4), len(ch) - 1)]; ok.append(m % 12 in {(kpc + c[2] + i) % 12 for i in Q[c[3]]})
    return np.mean([m % 12 in sc for m in midi]), np.mean(ok) if ok else np.nan

def aligned(m, tune, kpc, mode):
    """the reader's notes moved as a whole onto the reading in the chosen key; a note outside the key goes back to that reading"""
    d = m - tune; u, c = np.unique(d, return_counts=True); m = m - u[c.argmax()]; sc = {(kpc + s) % 12 for s in (MAJOR if mode == "major" else MINOR)}; return np.where([x % 12 in sc for x in m], m, tune)

if __name__ == "__main__":
    R = A.load(); dev = RD.songs("dev"); O = {(o["kind"], o["k"]): o for f in range(6) for o in pickle.loads((OT.OUT / f"fold_{f}.pkl").read_bytes())}; res = {}; rng = np.random.default_rng(0); rows = {r["k"]: r for r in TK.prepare() if r["k"].split("_")[1] in dev}
    for kind in ("real", "bad"):
        V = {}; so = []; clash = [[], [], []]
        for (kd, k), o in sorted(O.items()):
            if kd != kind or k not in rows: continue
            N = rows[k]["notes"] if kind == "real" else TK.bad(rows[k])["notes"]; y0 = MN.views(N)[1]
            if len(y0) != len(o["y"]): continue
            g = R.judge(N); b = g["beats"][0]; so.append(k.split("_")[1])
            for i in range(3):
                q = g["keys"][i]; tune = read_hum(N, key_hint=(q["key_pc"], q["mode"]), beat_hint=(b["tempo_bpm"], b["first_beat_s"]))["versions"]["song"]; t = np.array([n["midi"] for n in tune]); raw = y0 + o["pick"]; al = aligned(raw, t, q["key_pc"], q["mode"]); d = raw - t; u, c = np.unique(d, return_counts=True); clash[i].append(int(u[c.argmax()]) % 12 != 0)
                for n, m in (("rules", t), ("raw", raw), ("aligned", al)):
                    ik, ct = agree(m, tune, q["key_pc"], q["mode"]); T = o["y"]; e = m - y0; V.setdefault((i, n), []).append((TS.right(T, e), ik, ct))
        so = np.array(so); u = np.unique(so); ix = rng.integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); ci = lambda d: (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])]).round(1).tolist()
        res[kind] = dict(hums=len(so), songs=len(u), whole_tune_moved=[round(100 * float(np.mean(c)), 1) for c in clash], table={f"key{i} {n}": dict(zip(("right", "in_key", "chord_tone_on_strong"), (100 * np.nanmean(np.array(v), 0)).round(1).tolist())) for (i, n), v in V.items()}, aligned_minus_rules=ci(np.array(V[0, "aligned"])[:, 0] - np.array(V[0, "rules"])[:, 0]), raw_minus_rules=ci(np.array(V[0, "raw"])[:, 0] - np.array(V[0, "rules"])[:, 0]))
        print(kind, json.dumps(res[kind], indent=1), flush=True)
    (OT.OUT / "agree.json").write_text(json.dumps(res, indent=1))
