"""Control: the band model taught by written songs. python tools/band_written.py prepare | train ARM SEED | real SEED | all"""
import sys, pickle, time, collections
import numpy as np, torch
import band_pilot as BP
from band_pilot import O, R, ST, WI, Band
POP = R.parent / "datasets/pop909/POP909"; ARMS = ("exact110", "errors110", "errorsall")
NAME = {n: i for i, n in enumerate(("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"))} | {"C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10, "Cb": 11, "Fb": 4, "E#": 5, "B#": 0}
KIND = {"maj": (0, 4, 7), "min": (0, 3, 7), "min7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "7": (0, 4, 7, 10), "sus4": (0, 5, 7), "sus2": (0, 2, 7), "maj6": (0, 4, 7, 9), "min6": (0, 3, 7, 9), "dim": (0, 3, 6), "aug": (0, 4, 8), "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9)}
def melody(d):
    """(start, end, pitch) in seconds of the MELODY track"""
    import mido
    m = mido.MidiFile(d / f"{d.name}.mid"); tempo = []; o = []
    for tr in m.tracks:
        t = 0
        for e in tr:
            t += e.time
            if e.type == "set_tempo": tempo.append((t, e.tempo))
    tempo = sorted(tempo) or [(0, 500000)]; tempo = tempo if tempo[0][0] == 0 else [(0, 500000)] + tempo; tk = np.array([t for t, _ in tempo], float); us = np.array([x for _, x in tempo]) / 1e6 / m.ticks_per_beat; acc = np.r_[0, np.cumsum(np.diff(tk) * us[:-1])]; clock = lambda x: (lambda i: acc[i] + (x - tk[i]) * us[i])(np.searchsorted(tk, x, "right") - 1)
    for tr in m.tracks:
        if tr.name != "MELODY": continue
        t, on = 0, {}
        for e in tr:
            t += e.time
            if e.type == "note_on" and e.velocity > 0: on[e.note] = t
            elif e.type in ("note_on", "note_off") and e.note in on: o.append((clock(on.pop(e.note)), clock(t), e.note))
    return np.array(sorted(o), float)
def song(d, errors, rng):
    n = melody(d); end = min(n[-1, 1] + 1, 130.); n = n[n[:, 0] < end - 1]; g = len(n); t = np.arange(0, end, .01); f, v = np.full(len(t), 440.), np.zeros(len(t), bool); q = rng.uniform(.3, 1.1); c = (rng.normal(0, .85 * q, g) + np.linspace(-.5, .5, g) * rng.normal(0, 1.3 * q) + (rng.random(g) < .12 * q) * rng.choice([-2, -1, 1, 2], g)) if errors else np.zeros(g); on = n[:, 0] + (rng.normal(0, .04, g) if errors else 0)
    for a, b, m, e in zip(on, n[:, 1], n[:, 2], c): i, j = np.searchsorted(t, (a, b)); f[i:j] = 440 * 2 ** ((m + e - 69) / 12); v[i:j] = True
    X = BP.voice(t, f, v, end); Y = np.full((len(X), 12), 1e-3, np.float32); ok = np.zeros(len(X), bool)
    for l in (d / "chord_midi.txt").read_text().splitlines():
        a, b, h = l.split()
        if ":" not in h: continue
        r, k = h.split(":"); k = k.split("/")[0].split("(")[0]; tones = KIND.get(k, KIND["min" if k.startswith("min") else "maj"]); i, j = int(float(a) / ST + .5), int(float(b) / ST + .5); Y[i:j, [(NAME[r] + x) % 12 for x in tones]] += 1; ok[i:j] = True
    return dict(k=d.name, X=X, Y=Y / Y.sum(1, keepdims=True), ok=ok)
def prepare():
    D = [d for d in sorted(POP.iterdir()) if d.is_dir()]; bad = collections.Counter()
    for errors in (False, True):
        L = []; rng = np.random.default_rng(339)
        for d in D:
            try: L.append(song(d, errors, rng))
            except (OSError, ValueError, KeyError, EOFError, IndexError) as e: bad[type(e).__name__] += 1
        L = [r for r in L if len(r["X"]) > WI and r["ok"].mean() > .5]; (O / f"written_{int(errors)}.pkl").write_bytes(pickle.dumps(L)); print("errors" if errors else "exact", len(L), "songs", dict(bad), "check, melody on chord notes", round(float(np.mean([(r["X"][:, :12] * (r["Y"] > .1))[r["ok"]].sum() / r["X"][:, :12][r["ok"]].sum() for r in L])), 2), flush=True)
def train(arm, seed, steps=500):
    torch.set_num_threads(3); torch.manual_seed(seed); rng = np.random.default_rng(seed); L = pickle.loads((O / f"written_{int(arm != 'exact110')}.pkl").read_bytes()); L = L if arm == "errorsall" else [L[i] for i in np.random.default_rng(seed + 50).choice(len(L), 110, False)]; M = Band(); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, steps, pct_start=.1)
    for s in range(steps):
        Q = [L[i] for i in rng.choice(len(L), 12)]; a = [rng.integers(0, len(r["X"]) - WI) for r in Q]; A, B, K = (torch.from_numpy(np.stack([r[z][i:i + WI] for r, i in zip(Q, a)])) for z in ("X", "Y", "ok")); l = -((B.float() * torch.log_softmax(M(A), 2)).sum(2) * K).sum() / K.sum(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
    torch.save(M.state_dict(), O / f"writtenmodel_{arm}_{seed}.pt"); print(arm, seed, len(L), "songs loss", round(l.item(), 3), flush=True)
def report():
    from race_key import A, heard, tunes, OUT, SC, KJ, KS, H, chances, play, hold, right, tuning, json
    torch.set_num_threads(4); Rr = A.load(); Hd = heard(); P = [r for p in sorted((OUT / "parts2").glob("*.json")) for r in [json.loads(p.read_text())] if r["cost"] < .9 * r["next"]]; Ms, Bs = [], {}
    for n, F in [("REAL BANDS", [O / f"bandmodel_{s}.pt" for s in (5, 6, 7)])] + [(f"written {a}", [O / f"writtenmodel_{a}_{s}.pt" for s in ((5, 6, 7) if a in ("corrected", "semitone") else (5, 6))]) for a in ARMS]:
        for i, p in enumerate(F): B = Band(); B.load_state_dict(torch.load(p, weights_only=True)); Bs[n, i] = B.eval()
    for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
    cut = float(np.mean([c for _, c in Ms])); Z = {}
    for r in P:
        h = Hd[r["q"]]; t = np.array(r["t"]); c = np.array(r["sung"], float); ok = np.isfinite(c); t = t[ok]; T = np.array(r["true"], float)[ok]; WR = [np.array(w["true"], float)[ok] for w in r["decoys"]]
        with torch.no_grad(): p = np.mean([torch.sigmoid(M(torch.from_numpy(h["x"].astype(np.float32))[None]))[0].numpy() for M, _ in Ms], 0)
        N = H.with_pitch(H.to_notes(p[:, 0], p[:, 1], cut), h["t"], h["f"], h["v"], h["e"])
        if len(N) < 5: continue
        X = BP.voice(h["t"], h["f"], h["v"], h["t"][-1] + ST, tuning(np.array([n["cents"] for n in N]) / 100 + 69)); w = X[:, 12] > .2; lp = np.log(chances(Rr, N) + 1e-6); pick = {("Key Judge", 0): int(lp.argmax())}; done = {}
        for n, B in Bs.items():
            with torch.no_grad(): g = torch.softmax(B(torch.from_numpy(X)[None]), 2)[0].numpy()[w].mean(0)
            pick[n] = int((lp + 10 * np.array([np.corrcoef(np.roll(KS[m == "minor"], k), g)[0, 1] for k, m in KJ.KEYS])).argmax())
        for n, k in pick.items():
            if k not in done: y = hold(t, *play(Rr, N, k)); done[k] = right(y, T).mean() - np.mean([right(y, q).mean() for q in WR])
            Z.setdefault(n, {}).setdefault(r["s"], []).append(100 * done[k])
    for a in dict.fromkeys(n for n, _ in Z): m = np.array([[np.mean(v) for v in Z[n].values()] for n in Z if n[0] == a]); print(f"{a:20s} lift {m.mean():.1f} | runs {m.mean(1).round(1).tolist()} | by singer {m.mean(0).round(1).tolist()}", flush=True)
if __name__ == "__main__": a = sys.argv[1:]; {"prepare": prepare, "all": report}[a[0]]() if len(a) == 1 else BP.train(int(a[1])) if a[0] == "real" else train(a[1], int(a[2]))
