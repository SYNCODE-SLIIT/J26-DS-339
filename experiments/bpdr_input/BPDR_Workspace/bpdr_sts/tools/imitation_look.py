"""Building half only: where is the voice, is the played tune in the recording, and what did the study's authors measure by hand?"""
import sys; from imitation import *; import soundfile as sf
from concurrent.futures import ProcessPoolExecutor
def one(f):
    import parselmouth
    c = json.loads(f.read_text()); x, sr = sf.read(f.with_suffix(".wav"), always_2d=True); e = np.sqrt((x ** 2).mean(0)); x = x[:, int(e.argmax())]; n = int(.1 * sr); L = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)); db = 20 * np.log10(L / L.max() + 1e-6)
    p = parselmouth.Sound(x, sampling_frequency=float(sr)).to_pitch_ac(time_step=.01, pitch_floor=75, pitch_ceiling=900); q = p.selected_array["frequency"]; t = p.xs(); s = np.where(q > 0, 69 + 12 * np.log2(np.maximum(q, 1) / 440), np.nan)
    played = []                                       # is the played note heard at its own time, at its own pitch?
    for i, m in enumerate(c["notes"]): k = (t > i * .85 + .25) & (t < i * .85 + .75); v = s[k]; played.append(bool(np.isfinite(v).sum() > 20 and abs(np.nanmedian(v) - m) < .3))
    return dict(who=c["who"], sr=sr, ch=len(e), other=float(20 * np.log10(np.sort(e)[0] / e.max() + 1e-6)) if len(e) > 1 else None, seconds=len(x) / sr, before=float(np.median(db[:42])), after=float(np.percentile(db[43:], 90)), played=sum(played), first=float(next((a for a in t[(t > 4.3) & np.isfinite(s)]), np.nan)), early=float(np.isfinite(s[(t > 3.9) & (t < 4.3)]).mean()), last=float(t[np.isfinite(s)].max()) if np.isfinite(s).any() else None)
if __name__ == "__main__":
    F = sorted((OUT / "dev").glob("*.json"))
    with ProcessPoolExecutor(4) as E: Q = list(E.map(one, F, chunksize=10))
    for w in split()["dev_people"]: Z = [q for q in Q if q["who"] == w]; g = lambda k: np.round(np.nanmedian([q[k] for q in Z if q[k] is not None] or [np.nan]), 1); print(w, len(Z), "rate", Z[0]["sr"], "ch", Z[0]["ch"], "other channel dB", g("other"), "s", g("seconds"), "| loud while playing", g("before"), "loud after", g("after"), "| played notes heard", np.mean([q["played"] for q in Z]).round(1), "of 5 | voice from", g("first"), "10%", np.nanpercentile([q["first"] for q in Z], 10).round(1), "to", g("last"), "| voice at 3.9-4.3", g("early"))
