"""The answer only: everything up to the end of the played tune is cut away. Fixed rule, chosen on the building half.
The voice starts where the sound first gets 5 dB louder than the loudest moment of the played tune (0 to 3.8 s) for at least 60 ms; cut .12 s before, never before 3.9 s. Nothing found by 6 s: cut at 4.6 s, counted."""
import sys; from imitation import *; import soundfile as sf
def answer(f):
    x, sr = sf.read(f, always_2d=True); x = x[:, int((x ** 2).sum(0).argmax())]; n = int(.02 * sr); L = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)); L = np.convolve(L, np.ones(3) / 3, "same"); k = int(3.8 / .02); up = L > L[:k].max() * 10 ** (5 / 20); i = next((i for i in range(k, int(6 / .02)) if up[i: i + 3].all()), None)
    a = max(3.9, i * .02 - .12) if i is not None else 4.6; y = x[int(a * sr):]; m = int(.01 * sr); y = y.copy(); y[:m] *= np.linspace(0, 1, m); return y, sr, a, i is not None
def hand(who, z=None):
    """trial -> five pitches in semitones measured by the study's authors (nan where they could not)"""
    z = z or archive(); out = {}
    for n in z.namelist():
        if re.fullmatch(rf"data/subject_{who}/sing_recordings/.*\.csv", n):
            for m in re.finditer(r"s\d+_trial(\d+)_[A-Za-z0-9_]*?((?:,[^,\ss]*){5})", z.read(n).decode(errors="replace")):
                v = [float(q) if re.fullmatch(r"[\d.]+", q) and float(q) > 0 else np.nan for q in m[2].split(",")[1:]]; out[int(m[1])] = [69 + 12 * np.log2(q / 440) for q in v]
    return out
if __name__ == "__main__":
    import parselmouth, collections; s = split(); z = archive(); Q = collections.defaultdict(list); H = {w: hand(w, z) for w in s["dev_people"]}
    for f in sorted((OUT / "dev").glob("*.json"))[int(sys.argv[1])::int(sys.argv[2])]:
        c = json.loads(f.read_text()); y, sr, a, ok = answer(f.with_suffix(".wav")); p = parselmouth.Sound(y, sampling_frequency=float(sr)).to_pitch_ac(time_step=.01, pitch_floor=75, pitch_ceiling=900).selected_array["frequency"]; v = p[(p > 0)][:25]; first = 69 + 12 * np.log2(np.median(v) / 440) if len(v) else np.nan; h = np.array(H[c["who"]].get(c["trial"], [np.nan] * 5)); Q[c["who"]].append((a, ok, len(y) / sr, abs(first - h[0]) < 1.5, abs(first - c["notes"][4]) < .3, np.isfinite(h).sum(), np.nanmedian(h - c["notes"]), np.nanmean(np.abs(h - np.array(c["notes"]) - np.round(np.nanmedian(h - c["notes"]))) > .5), np.nanstd(np.diff(h) - np.diff(c["notes"]))))
    for w, L in Q.items(): L = np.array(L, float); print(w, len(L), "cut at", np.percentile(L[:, 0], [0, 50, 100]).round(1), "not found", int((1 - L[:, 1]).sum()), "| answer s", L[:, 2].min().round(1), "| begins on the first sung note", int(L[:, 3].sum()), "on the last played note", int(L[:, 4].sum()), "| by hand notes", np.nanmean(L[:, 5]).round(2), "shift", np.nanmedian(L[:, 6]).round(1), "| wrong semitone sung %", (100 * np.nanmean(L[:, 7])).round(), "step error", np.nanmean(L[:, 8]).round(2))
