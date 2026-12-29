"""Pilot, idea 4: does the app give the same answer twice? 8 copies of each recording that sound the same (10 to 45 ms cut from the start, noise at -60 dB, loudness +-1 dB). Build singers only.
Rules set before running: (a) at least 5% of singing time gets another note; (b) disagreement between copies raises the AUC for 'this moment is wrong' by .03 or more over the app's own confidence, singer left out; (c) voting gives at least 2 points more lift than one reading, and more than averaging the finder's chances.
python tools/idea_same_twice.py PART OF | all"""
from race_key import *
O = OUT / "ideas"; O.mkdir(exist_ok=True); from bpdr_sts.hum_tune import pick_chords
def read(N, R):
    if len(N) < 5: return None
    g = R.judge(N); k, b = g["keys"][0], g["beats"][0]
    try: q = read_hum(N, key_hint=(k["key_pc"], k["mode"]), beat_hint=(b["tempo_bpm"], b["first_beat_s"]))
    except HumError: return None
    s = q["versions"]["song"]; sec = 60 / q["tempo_bpm"]; first = N[0]["on"] - q["versions"]["close"][0]["beat"] * sec; ch = pick_chords(s, q["key_pc"], q["mode"]); chord = lambda x: np.array([(ch[i][2] + q["key_pc"]) % 12 + 12 * (ch[i][3] == "m") for i in np.clip(((x - first) / sec // 4).astype(int), 0, len(ch) - 1)])
    return [n["on"] for n in N], [n["off"] for n in N], [int(n["midi"]) for n in s], (k["key_pc"] + (3 if k["mode"] == "minor" else 0)) % 12, k["chance"], b["tempo_bpm"], chord
def work(part, of):
    torch.set_num_threads(2); R = A.load(); Ms = []; res = []; files = {f.stem: f for f in (D / "build").glob("*.wav")}; P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]][part::of]
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms]))
    for r in P:
        t = np.array(r["t"]); ok = np.isfinite(np.array(r["sung"], float)); t = t[ok]; c = np.array(r["sung"], float)[ok]; x, sr = sf.read(files[r["q"]], dtype="float32"); rng = np.random.default_rng(int(r["q"].split("_")[1])); Y = []; Q = []
        for v in range(9):
            sh = 0 if v == 0 else int(rng.uniform(.010, .045) * sr); y = x[sh:]
            if v: y = np.clip(y * 10 ** (rng.uniform(-1, 1) / 20), -1, 1) + rng.normal(0, 1e-3 * np.sqrt(np.mean(x ** 2)), len(y))
            f = O / f"tmp_{part}.wav"; sf.write(f, y.astype(np.float32), sr, subtype="FLOAT"); y, _, tt, f0, vv = S._load_voice(f, "sing"); X = H.features(y, sr, tt, f0, vv); X = X[:len(X) // 2 * 2]; e = frame_energy_db(y, sr, tt)
            with torch.no_grad(): pr = np.mean([torch.sigmoid(M(torch.from_numpy(X.astype(np.float32))[None]))[0].numpy() for M, _ in Ms], 0)
            N = H.with_pitch(H.to_notes(pr[:, 0], pr[:, 1], cut), tt, f0, vv, e); a = read(N, R); s_ = sh / sr
            if a is None: Y.append(np.full(len(t), np.nan)); Q.append((np.full(len(t), -1), -1, 0., 0., np.full(len(t), np.nan))); continue
            Y.append(hold(t - s_, *a[:3])); raw = hold(t - s_, a[0], a[1], [n["cents"] / 100 + 69 for n in N]); Q.append((a[6](t - s_), a[3], a[4], a[5], raw)); 
            if v == 0: keep = (X, tt, f0, vv, e)
        res.append(dict(q=r["q"], s=r["s"], c=c, T=np.array(r["true"], float)[ok], W=[np.array(w["true"], float)[ok] for w in r["decoys"]], Y=np.array(Y), chords=np.array([q[0] for q in Q]), key=[q[1] for q in Q], chance=[q[2] for q in Q], tempo=[q[3] for q in Q], raw=np.array([q[4] for q in Q])))
    (O / f"tmp_{part}.wav").unlink(missing_ok=True); (O / f"twice_{part}.pkl").write_bytes(pickle.dumps(res)); print(part, len(res))
def report():
    L = [r for p in sorted(O.glob("twice_*.pkl")) for r in pickle.loads(p.read_bytes())]; who = SPLIT["build"]; by = lambda f: 100 * np.mean([np.mean([f(r) for r in L if r["s"] == s]) for s in who]); df = lambda a, b: np.mean(~((a == b) | (np.isnan(a) & np.isnan(b))))
    print(len(L), "recordings\n(a) between two copies: another note", round(by(lambda r: np.mean([df(r["Y"][0], y) for y in r["Y"][1:]])), 1), "% of time | another chord", round(by(lambda r: np.mean(r["chords"][0] != r["chords"][1:])), 1), "% | another scale", round(by(lambda r: np.mean(np.array(r["key"][1:]) != r["key"][0])), 1), "% of copies | another beat speed", round(by(lambda r: np.mean(np.abs(np.log2(np.maximum(r["tempo"][1:], 1) / max(r["tempo"][0], 1))) > .06)), 1), "%")
    F, G_, y_, w_ = [], [], [], []
    for r in L:
        y0 = r["Y"][0]; u = right(y0, r["T"]); dis = np.mean([~((r["Y"][i] == y0) | (np.isnan(r["Y"][i]) & np.isnan(y0))) for i in range(1, 9)], 0); raw = r["raw"][0]; away = np.nan_to_num(np.abs(raw - np.round(raw)), nan=.5); move = np.nan_to_num(np.abs(raw - y0), nan=1.); F.append(np.c_[np.full(len(y0), r["chance"][0]), away, move, np.isnan(y0)]); G_.append(dis); y_.append(~u); w_ += [r["s"]] * len(y0)
    from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score as auc
    F, G_, y_, w_ = np.vstack(F), np.concatenate(G_), np.concatenate(y_), np.array(w_); a1, a2, a3 = [], [], []
    for s in who:
        k = w_ == s; f1 = LogisticRegression(max_iter=500).fit(F[~k], y_[~k]).predict_proba(F[k])[:, 1]; f2 = LogisticRegression(max_iter=500).fit(np.c_[F, G_][~k], y_[~k]).predict_proba(np.c_[F, G_][k])[:, 1]; a1.append(auc(y_[k], f1)); a2.append(auc(y_[k], f2)); a3.append(auc(y_[k], G_[k]))
    print("(b) finding wrong moments, AUC by singer: own confidence", np.round(a1, 3), "| disagreement alone", np.round(a3, 3), "| both", np.round(a2, 3), "| gain", round(np.mean(a2) - np.mean(a1), 3)); print("    moments where all copies agree:", round(100 * np.mean(G_ == 0), 1), "% of time, wrong", round(100 * y_[G_ == 0].mean(), 1), "% | where half or more disagree:", round(100 * np.mean(G_ >= .5), 1), "%, wrong", round(100 * y_[G_ >= .5].mean(), 1), "%")
    def lift(f): return by(lambda r: (lambda y: right(y, r["T"]).mean() - np.mean([right(y, w).mean() for w in r["W"]]))(f(r)))
    def vote(r): Z = np.where(np.isnan(r["Y"]), -99, r["Y"]); m = np.array([np.bincount((z + 99).astype(int)).argmax() - 99. for z in Z.T]); return np.where(m == -99, np.nan, m)
    def best_copy(r): return r["Y"][int(np.argmax([np.mean([1 - df(a, b) for b in r["Y"]]) for a in r["Y"]]))]
    def by_key(r): return r["Y"][int(np.argmax(r["chance"]))]
    print("(c) lift: one reading", round(lift(lambda r: r["Y"][0]), 1), "| mean of copies", round(np.mean([lift(lambda r, i=i: r["Y"][i]) for i in range(1, 9)]), 1), "| vote", round(lift(vote), 1), "| most typical copy", round(lift(best_copy), 1), "| copy most sure of its key", round(lift(by_key), 1), "| CHEAT best copy", round(lift(lambda r: r["Y"][int(np.argmax([right(y, r["T"]).mean() for y in r["Y"]]))]), 1))
if __name__ == "__main__": report() if sys.argv[1] == "all" else work(int(sys.argv[1]), int(sys.argv[2]))
