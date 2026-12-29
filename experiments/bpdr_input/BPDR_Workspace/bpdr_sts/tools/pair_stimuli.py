"""Clips for the A or B listening test. python tools/pair_stimuli.py  (rules: PLAN.md, FIT TEST version 2)
Voices: vocadito (Bittner et al. 2021, Creative Commons), https://zenodo.org/records/5557945"""
from fit_stimuli import *
OUT = Path(__file__).resolve().parents[1] / "results/pair_test/clips"; LOUD = 1.5
def cut(n, low=10., high=13.):
    """the first phrase or phrases: ends at the longest pause between low and high seconds"""
    x, sr, N, key, t = voice(n, 14.); g = [((N[i + 1]["on"] if i + 1 < len(N) else N[i]["off"]) - N[i]["off"], i) for i in range(len(N)) if low <= N[i]["off"] <= high]; i = max(g)[1]; return x[: int((N[i]["off"] + .3) * sr)], sr, N[: i + 1], key, t
def clips(n, up, judge):
    x, sr, N, (k, q), t = cut(n); b = judge(N)["beats"][0]; beat = (b["tempo_bpm"], b["first_beat_s"]); s = 1 if up else -1
    M = {w: mix(x, sr, N, ((k + a) % 12, q), beat, t, m) for w, a, m in (("right", 0, 0), ("half", 0, s), ("far", 0, 6), ("near", 7 * s, 0), ("whole", 2 * s, 0))}; R0 = M["right"]
    for w, r in M.items(): assert len(r["voice"]) == len(R0["voice"]) and np.allclose(r["voice"], R0["voice"]) and abs(r["start"] - R0["start"]) < 1e-6 and r["tempo_bpm"] == R0["tempo_bpm"], (n, w, "not the same voice, start or speed")
    Y = {w: trim(r["voice"] + LOUD * r["music"], sr, r["wait"] + N[-1]["off"]) for w, r in M.items()}; g = .93 / max(np.abs(y).max() for y in Y.values()); move = dict(half=s, far=6)
    I = {w: dict(on_chord=round(held(N, dict(r, chords=[(u, v, (p + move.get(w, 0)) % 12) for u, v, p in r["chords"]]), t), 2), changes=sum(a != b for a, b in zip(*(lambda c: (c, c[1:]))([tuple(p for _, _, p in r["chords"][j:j + 3]) for j in range(0, len(r["chords"]), 3) if r["chords"][j][0] < r["wait"] + N[-1]["off"]])))) for w, r in M.items()}
    return {w: (y * min(g, 1.)).astype(np.float32) for w, y in Y.items()}, sr, I
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); (OUT.parent / ".gitignore").write_text("*\n"); J = A.load().judge; L = {}
    for i, n in enumerate(SONGS):
        Y, sr, I = clips(n, bool(i % 2), J); [sf.write(OUT / f"{n}_{w}.wav", y, sr, subtype="PCM_16") for w, y in Y.items()]; L[str(n)] = I; print(n, round(len(Y["right"]) / sr, 1), "s; chord changes", I["right"]["changes"], "; on chord", {w: v["on_chord"] for w, v in I.items()}, flush=True)
    Y, sr, I = clips(EX, True, J); [sf.write(OUT / f"example_{w}.wav", Y[v], sr, subtype="PCM_16") for w, v in (("fits", "right"), ("clashes", "far"))]; print("example", {w: v["on_chord"] for w, v in I.items()}); (OUT / "clips.json").write_text(json.dumps(L, indent=1))
