"""Self-fitting: play test tunes to an unknown note reader, pick the edit length, or switch off. Rule in PLAN.md.
python tools/self_fit.py probe READER | base READER | run READER PART OF | score"""
from window_study import *
import librosa, parselmouth
O10 = R / "results/self_fit"; SCALES = (.25, .5, 1., 1.5, 2., 3.); B0, A0 = .09, .07
KNOWN = ("pyin1024", "pyin2048", "pyin4096", "pyin8192"); NEW = ("pyin3072", "pyin6144", "yin4096", "praat16", "praat75")
def tune(seed, low):
    """A made-up voice whose note times are known: 14 notes, glides, small dips, one voice"""
    r = np.random.default_rng(seed); d = r.uniform(.14, .5, 14); on = .4 + np.r_[0, np.cumsum(d)[:-1]]; p = [low + 5.]
    while len(p) < 14:
        q = p[-1] + r.choice([-5, -4, -3, -2, -2, -1, 1, 2, 2, 3, 4, 5])
        if low <= q <= low + 14: p.append(q)
    p = np.array(p); n = int((on[-1] + d[-1] + .4) * H.SR); t = np.arange(n) / H.SR; m = np.full(n, p[0]); a = np.ones(n); lv = 10 ** (r.uniform(-9, 0, 14) / 20); a *= np.interp(t, np.ravel(np.c_[on + .01, on + d - .01]), np.repeat(lv, 2))
    for i in range(1, 14): m += (p[i] - p[i - 1]) / (1 + np.exp(-np.clip((t - on[i]) / r.uniform(.006, .02), -50, 50))); a *= 1 - r.choice([0., .3, .6, .9]) * np.exp(-((t - on[i] + .02) / .025) ** 2)
    m += .15 * np.sin(2 * np.pi * 5.3 * t); f = 440 * 2 ** ((m - 69) / 12); ph = 2 * np.pi * np.cumsum(f) / H.SR; x = np.zeros(n)
    for k in range(1, 16): x += np.sin(k * ph) * (.6 / k + np.exp(-((k * f - 600) / 200) ** 2) + .4 * np.exp(-((k * f - 1500) / 300) ** 2)) * (k * f < 9000)
    a *= np.clip((t - on[0]) / .03, 0, 1) * np.clip((on[-1] + d[-1] - t) / .05, 0, 1); x *= a; x = .5 * x / np.abs(x).max() + r.normal(0, .001, n); return x, np.c_[on, d, p]
def make(name):
    if name.startswith("pyin"): return reader(int(name[4:]))
    H._next_part()
    from melody_understanding.features import segment_notes
    def r(x):
        x = np.asarray(x, float)
        if name.startswith("yin"):
            w = int(name[3:]); f = librosa.yin(x, fmin=librosa.note_to_hz("C2"), fmax=1050, sr=H.SR, frame_length=w, hop_length=256); e = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0][:len(f)]; v = e > .03 * e.max(); t = np.arange(len(f)) * 256 / H.SR
        else:
            q = parselmouth.Sound(x, H.SR).to_pitch_ac(time_step=256 / H.SR, pitch_floor=float(name[5:]), pitch_ceiling=1050., very_accurate=False); f = q.selected_array["frequency"]; v = f > 0; t = q.xs()
        return AR([[q["onset_s"], q["duration_s"], q["pitch_midi"]] for q in segment_notes(dict(f0_hz=np.where(v, f, np.nan), voiced=v, times_s=t, voiced_probability=v.astype(float)), len(x) / H.SR)])
    return r
def scaled(s): H.BEFORE, H.AFTER = B0 * s, A0 * s
def probe(name):
    rd = make(name); Z = [tune(1, 45), tune(2, 57), tune(3, 50)]; right = lambda a, T: np.abs(H.errors(a, T)[1:]) <= .05; A = [rd(x) for x, _ in Z]; base = float(np.mean([right(a, T).mean() for a, (_, T) in zip(A, Z)])); out = {}
    for s in SCALES: scaled(s); out[str(s)] = float(np.mean([right(H.shape(x, T, rd)[3], T).mean() for x, T in Z]))
    (O10 / f"probe_{name}.json").write_text(json.dumps(dict(base=base, by=out))); print(name, "test notes right before", round(100 * base), "| by edit length", {k: round(100 * v) for k, v in out.items()}, flush=True)
def base(name):
    rd = make(name); whole = lambda T: np.c_[AR(T)[:, :2], np.round(AR(T)[:, 2])]; P = sorted(C.glob("*.json"))[::4]; S_ = {"hum": [], "sung": []}
    for p in P: q = json.loads(p.read_text()); a = rd(load(q)); S_[q["kind"]].append(np.mean([f1(whole(a), whole(l)) for l in q["labels"]]))
    print(name, {k: (len(v), round(float(np.mean(v)), 1)) for k, v in S_.items()}, flush=True)
def choose(name):
    q = json.loads((O10 / f"probe_{name}.json").read_text()); b = max(q["by"].values()); ok = [float(k) for k, v in q["by"].items() if v >= b - .03]; return 0. if b - q["base"] < .05 else ok[len(ok) // 2]
def run(name, i, m):
    rd = make(name); s = choose(name)
    for p in sorted(C.glob("*.json"))[i::m]:
        f = O10 / f"{name}_{p.name}"
        if f.is_file(): continue
        q = json.loads(p.read_text()); x = load(q); T = AR(q["inside"]); scaled(1.); _, _, a, b = H.shape(x, T, rd); out = dict(before=a.tolist(), fixed=b.tolist(), fitted=a.tolist(), blind=a.tolist())
        if s:
            scaled(s); out["fitted"] = b.tolist() if s == 1 else H.shape(x, T, rd)[3].tolist(); out["blind"] = rd(x * H.gain(np.full(len(T), .5), T[:, 0], len(x))).tolist()
        f.write_text(json.dumps(out))
if __name__ == "__main__":
    a = sys.argv
    if a[1] in ("probe", "base"): globals()[a[1]](a[2])
    elif a[1] == "choose": print({n: choose(n) for n in KNOWN + NEW if (O10 / f"probe_{n}.json").is_file()})
    elif a[1] == "run": run(a[2], int(a[3]), int(a[4]))
    elif a[1] == "score":
        whole = lambda T: np.c_[AR(T)[:, :2], np.round(AR(T)[:, 2])]; r = np.random.default_rng(0); res = {}; SR2.VOICE = {}; import csv
        for c in (R.parent / "datasets/vocadito").rglob("*metadata*.csv"):
            for z in csv.reader(open(c, encoding="utf8")):
                if z and z[0].strip().isdigit(): SR2.VOICE[z[0].strip()] = z[1].strip()
        def cuts(a, l):
            """% of true notes split into two or more read notes, and joined with a neighbour (cover of 40% or more, close to Molina et al.)"""
            A, L = whole(a), whole(l); o = np.maximum(0, np.minimum(A[:, None, 0] + A[:, None, 1], L[None, :, 0] + L[None, :, 1]) - np.maximum(A[:, None, 0], L[None, :, 0])) if len(A) else np.zeros((0, len(L))); same = np.abs(A[:, None, 2] - L[None, :, 2]) <= 1 if len(A) else o > 0
            part = (o >= .4 * A[:, 1][:, None]) & same & (o > 0); cover = (o >= .4 * L[:, 1][None]) & same; split = (part.sum(0) >= 2) & ((o * part).sum(0) >= .4 * L[:, 1]); join = (cover & (cover.sum(1) >= 2)[:, None]).any(0); return 100 * split.mean(), 100 * join.mean()
        for name in NEW:
            F = sorted(O10.glob(name + "_*.json")); print(f"\n{name}: length {choose(name)}")
            for kind in ("hum", "sung"):
                Q = [{**json.loads((C / f.name[len(name) + 1:]).read_text()), **json.loads(f.read_text())} for f in F if f.name[len(name) + 1:].startswith(kind)]
                P = sorted({person(q) for q in Q}); I = r.integers(0, len(P), (4000, len(P))); by = lambda e: np.array([e[[person(q) == p for q in Q]].mean() for p in P]); ci = lambda g: np.percentile(g[I].mean(1), [2.5, 97.5]).round(1).tolist()
                S_ = {k: np.array([np.mean([f1(whole(q[k]), whole(l)) for l in q["labels"]]) for q in Q]) for k in ("before", "fixed", "fitted", "blind")}; row = {k: [round(float(v.mean()), 1), round(float(by(v - S_["before"]).mean()), 1), ci(by(v - S_["before"]))] for k, v in S_.items() if k != "before"}
                for x, y in (("fitted", "fixed"), ("fitted", "blind")): g = by(S_[x] - S_[y]); row[f"{x} minus {y}"] = [round(float(g.mean()), 1), ci(g)]
                row["split, joined %"] = {k: np.mean([np.mean([cuts(q[k], l) for l in q["labels"]], 0) for q in Q], 0).round(1).tolist() for k in ("before", "fixed", "fitted")}
                res[f"{name} {kind}"] = dict(n=len(Q), people=len(P), before=round(float(S_["before"].mean()), 1), **row); print(" ", kind, len(Q), "before", res[f"{name} {kind}"]["before"], *[f"| {k} {v}" for k, v in row.items()])
        (O10 / "result.txt").write_text(json.dumps(res, indent=1))
