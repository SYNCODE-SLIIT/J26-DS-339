"""Are the words still clear when they are sung on a hummed tune? Rule in PLAN.md (Clear words). python tools/clear_words.py make|judge [last]"""
import difflib, json, os, re, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools"), str(R.parent / "tune_helper"), str(R.parent / "component1")]
from tune_check import D, sound, phones
O = R / os.environ.get("OUT", "results/clear_words"); WAYS = os.environ.get("WAYS", "old:.25,world:.25,mix:.25,psola:.25").split(","); LAST = "last" in sys.argv
def people(): P = sorted(p.name for p in D.iterdir() if p.is_dir()); return P[1::2] if LAST else P[0::2]
def one(a):
    from tune_helper import better as B; from component1.handover import next_reader
    who, song, other, tune = a; r, z = sound(D / who / "read" / f"{song}.wav"), sound(D / other / "sing" / f"{tune}.wav"); s = phones(D / who / "read" / f"{song}.txt"); t0 = s[0][1]; end = next(s[k][2] for k in range(len(s)) if k + 1 == len(s) or (s[k][2] - t0 > 5.5 and s[k + 1][1] - s[k][2] > .12)); end = min(end, t0 + 9); x = r[int(max(0, t0 - .2) * 22050): int((end + .15) * 22050)]; h0 = phones(D / other / "sing" / f"{tune}.txt")[0][1]; hum = z[int(max(0, h0 - .2) * 22050):][: (8 if tune != song else 13) * 22050]; n = f"{who}_{song}"; sf.write(O / f"{n}__said.wav", x, 22050); out = {}
    P = {}
    for q in WAYS:
        how, short = q.split(":")
        try:
            if short not in P: P[short] = B.plan(x, hum, float(short)) if short[0] != "p" else B.plan(x, hum, pace=float(short[1:]))
            w, V = P[short]; v = V[0]; y = B.render(w, v, how); sf.write(O / f"{n}__{how}{short}.wav", y, 22050); N = next_reader(y); best = 0
            for shift in np.arange(-.5, .51, .05):                       # finish() cuts the quiet start, so the start is found again
                g = np.arange(0, len(y) / 22050, .01); want = np.full(len(g), np.nan); got = want.copy()
                for k in v["notes"]:
                    if not k["steps"]: m = (g >= k["onset_s"] + shift + .05) & (g < k["onset_s"] + shift + k["duration_s"] * .7); want[m] = k["midi"]
                for o, d, m in N: got[(g >= o) & (g < o + d)] = m
                k = np.isfinite(want) & np.isfinite(got); best = max(best, 100 * np.mean(want[k] == got[k]) if k.any() else 0)
            out[how + short] = round(float(best), 1)
        except B.CanNot as e: out[how + short] = None; print(n, q, e, flush=True)
    return n, out
def words(t): return re.sub(r"[^a-z' ]", " ", t.lower().replace("’", "'")).split()
def at16(f): from scipy.signal import resample_poly; return resample_poly(sf.read(f)[0], 320, 441).astype(np.float32)
_M = None
def say(f):
    global _M
    from faster_whisper import WhisperModel
    if _M is None: _M = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
    c = Path(str(f)[:-4] + ".txt")
    if not c.is_file() or c.stat().st_mtime < Path(f).stat().st_mtime: c.write_text(" ".join(q.text for q in _M.transcribe(at16(f), beam_size=2, language="en", temperature=0., condition_on_previous_text=False, without_timestamps=True, max_new_tokens=80)[0]), encoding="utf-8")
    return str(f), words(c.read_text(encoding="utf-8"))
def judge():
    J = json.loads((O / ("pitch_last.json" if LAST else "pitch.json")).read_text()); F = [str(O / f"{n}__{k}.wav") for n in J for k in ["said"] + [k for k in J[n] if J[n][k] is not None]]; T = {}
    with ProcessPoolExecutor(2) as E: H = dict(E.map(say, F, chunksize=2))
    for n in J:
        a = H[str(O / f"{n}__said.wav")]; T[n] = dict(said=" ".join(a))
        for k in J[n]:
            if J[n][k] is not None: b = H[str(O / f"{n}__{k}.wav")]; T[n][k] = round(100 * sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / max(1, len(a)), 1); T[n][k + "_text"] = " ".join(b)
    (O / ("words_last.json" if LAST else "words.json")).write_text(json.dumps(T, indent=1)); print(len(T), "clips,", sum(len(t["said"].split()) for t in T.values()), "words")
    for k in next(iter(J.values())): v = [T[n][k] for n in T if k in T[n]]; print(f"{k:10s} words found {np.mean(v):5.1f}  right semitone {np.mean([J[n][k] for n in J if J[n][k] is not None]):5.1f}  clips {len(v)}")
if __name__ == "__main__":
    O.mkdir(exist_ok=True)
    if sys.argv[1] == "judge": judge(); sys.exit()
    J = []; al = sorted(p.name for p in D.iterdir() if p.is_dir())
    for w in people():
        for p in sorted((D / w / "read").glob("*.wav"))[:2]:
            o = [q for q in al if q != w and (D / q / "sing" / p.name).is_file()]
            if "other" in sys.argv: q = al[(al.index(w) + 5) % 12]; J.append((w, p.stem, q, next(z.stem for z in sorted((D / q / "sing").glob("*.wav"))[len(J) % 3:] if z.stem != p.stem)))
            elif o: J.append((w, p.stem, o[0], p.stem))
    with ProcessPoolExecutor(3) as E: Z = dict(E.map(one, J))
    (O / ("pitch_last.json" if LAST else "pitch.json")).write_text(json.dumps(Z, indent=1)); print(Z)
