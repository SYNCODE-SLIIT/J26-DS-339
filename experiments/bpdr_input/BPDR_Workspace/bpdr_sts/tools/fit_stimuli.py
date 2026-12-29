"""Makes the clips of the fit test and the two examples. python tools/fit_stimuli.py  (rules: PLAN.md, FIT TEST)
Voices: vocadito (Bittner et al. 2021, Creative Commons), https://zenodo.org/records/5557945"""
from song_key import *
from tuned_mix import mix
from bpdr_sts.preprocess import preprocess_universal_vocal
D_ = Path(__file__).resolve().parents[1] / "results/fit_test/clips"; SONGS = [1, 2, 11, 12, 27, 37]; EX = 29
WAYS = lambda i: dict(right=0, fifth_up=7, fifth_down=5, whole_step=2 if i % 2 else 10, half_step=1 if i % 2 else 11, far=6)
def voice(n, most=13.):
    q = np.loadtxt(RF.V / f"Annotations/Notes/vocadito_{n}_notesA1.csv", delimiter=",", ndmin=2); m = 12 * np.log2(q[:, 1] / 440) + 69; w = np.minimum(q[:, 2], 2); t = float(-np.angle((w * np.exp(2j * np.pi * m)).sum()) / (2 * np.pi)); k = SL.key(np.bincount(np.round(m + t).astype(int) % 12, w, 12))[0]
    q0 = max(0., q[0, 0] - .3); keep = q[:, 0] + q[:, 2] <= q0 + most; end = float((q[keep, 0] + q[keep, 2]).max()) + .3; x, sr = sf.read(RF.V / f"Audio/vocadito_{n}.wav", dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = preprocess_universal_vocal(x[int(q0 * sr):int(end * sr)], sr)[0]
    return x, sr, [dict(on=float(a - q0), off=float(a + d - q0), cents=float(100 * (z - 69)), db=-20.) for (a, _, d), z in zip(q[keep], m[keep])], (k % 12, "minor" if k > 11 else "major"), t
def trim(y, sr, end):
    """ends soon after the voice, with a short fade"""
    y = y[: int((end + .9) * sr)].copy(); k = min(len(y), int(.6 * sr)); y[-k:] *= np.linspace(1, 0, k); return y
def held(N, r, t):
    """share of the sung time on a note of the chord that is playing"""
    a = b = 0.
    for n in N:
        for s in np.arange(n["on"], n["off"], .05): p = round(n["cents"] / 100 + 69 + t) % 12; b += 1; a += any(u <= s + r["wait"] < v and p == c for u, v, c in r["chords"])
    return a / max(b, 1)
if __name__ == "__main__":
    D_.mkdir(parents=True, exist_ok=True); (D_.parent / ".gitignore").write_text("*\n"); R_ = A.load(); L = []
    for i, n in enumerate(SONGS):
        x, sr, N, (k, q), t = voice(n); b = R_.judge(N)["beats"][0]
        for w, s in WAYS(i).items(): r = mix(x, sr, N, ((k + s) % 12, q), (b["tempo_bpm"], b["first_beat_s"]), t); assert (r["key_pc"], r["mode"]) == ((k + s) % 12, q); r["song"] = trim(r["song"], sr, r["wait"] + N[-1]["off"]); name = f"{n}_{w}.wav"; sf.write(D_ / name, r["song"], sr, subtype="PCM_16"); L.append(dict(file=name, singer=n, way=w, seconds=round(len(r["song"]) / sr, 1), on_chord=round(held(N, r, t), 2)))
    x, sr, N, key, t = voice(EX, 9.); b = R_.judge(N)["beats"][0]
    for name, s in (("example_fits", 0), ("example_clashes", 1)): r = mix(x, sr, N, key, (b["tempo_bpm"], b["first_beat_s"]), t, s); sf.write(D_ / f"{name}.wav", trim(r["song"], sr, r["wait"] + N[-1]["off"]), sr, subtype="PCM_16")
    (D_ / "clips.json").write_text(json.dumps(L, indent=1)); print(len(L), "clips; seconds", {r["singer"]: r["seconds"] for r in L}); [print(f"{w:10s} sung time on a chord note", round(float(np.mean([r["on_chord"] for r in L if r["way"] == w])), 2)) for w in WAYS(0)]
