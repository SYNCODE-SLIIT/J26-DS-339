"""Step a) of the race: today's app on the 4 BUILD singers of Tararira. python tools/race_score.py read SINGER | all
The closed singers are refused here. Sung notes are lined up with the song's written tune from the sung pitches only, never from a method's answer."""
import json, sys, zipfile, collections
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[2] / "datasets/tararira_qbh"; OUT = Path(__file__).resolve().parents[1] / "results/race"; OFF = np.arange(-40, 40.1, .5); SKIP = 1.0
SPLIT = json.loads((D / "split.json").read_text())

def tunes(z=[None]):
    if z[0] is None: Z = zipfile.ZipFile(D / "melodies_midi.zip"); z[0] = {i: np.array([[float(q) for q in l.split()[:3]] for l in Z.read(f"melodies_midi/{i}").decode().splitlines() if len(l.split()) >= 3]) for i in range(1, 209)}
    return z[0]

def line_up(c, on, T, back=True):
    """c sung semitones, on start times, T written tune. Any part of T, any height. Costs: pitch distance (at most 2.5), rhythm, skipped notes. Returns cost a note and pairs."""
    n, m = len(c), len(T); P = T[:, 2]; du = np.r_[np.diff(on), np.median(np.diff(on))]; dv = np.r_[np.diff(T[:, 0]), .5]; lu, lv = np.log(np.maximum(du, .06)), np.log(np.maximum(dv, .06)); loc = np.array([np.median(lv[max(0, j - n // 2):j + n // 2 + 1]) for j in range(m)]); K = len(OFF)
    R = .35 * np.minimum(2, np.abs((lu - np.median(lu))[:, None] - (lv - loc)[None])); C = np.zeros((n + 1, m + 1, K)); W = np.zeros((n + 1, m + 1, K), np.int8); C[1:, 0] = (np.arange(1, n + 1) * SKIP)[:, None]; W[1:, 0] = 1
    for i in range(1, n + 1):
        S = np.minimum(2.5, np.abs(c[i - 1] + OFF[None] - P[:, None])) + R[i - 1][:, None]
        for j in range(1, m + 1):
            a, b, e = C[i - 1, j - 1] + S[j - 1], C[i - 1, j] + SKIP, C[i, j - 1] + SKIP; q = np.minimum(np.minimum(a, b), e); C[i, j] = q; W[i, j] = np.where(a <= q, 0, np.where(b <= q, 1, 2))
    j, k = np.unravel_index(int(np.argmin(C[n])), C[n].shape); cost = float(C[n, j, k]) / n; pairs = []; i = n
    while back and i > 0:
        w = W[i, j, k]
        if w == 0 and j > 0: pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif w == 1 or j == 0: i -= 1
        else: j -= 1
    return cost, pairs[::-1], float(OFF[k])

def read(singer):
    assert singer in SPLIT["build"], "closed singer"
    from bpdr_sts.full_speed import full_speed; full_speed()
    import serve_review as S
    from bpdr_sts import reader_app
    from bpdr_sts.hum_tune import read_hum
    from bpdr_sts.note_repair import frame_energy_db
    A = reader_app.load(); O = []
    for p in sorted((D / "build").glob(f"query_*_{singer}_*.wav")):
        x, sr, t, f0, v = S._load_voice(p, "hum or sing"); N = A.notes(x, sr, t, f0, v, frame_energy_db(x, sr, t))
        if len(N) < 5: print("too few notes, refused", p.stem, len(N)); O.append(dict(q=p.stem, singer=singer, on=[])); continue
        g = A.judge(N); k, b = g["keys"][0], g["beats"][0]
        tune = read_hum(N, key_hint=(k["key_pc"], k["mode"]), beat_hint=(b["tempo_bpm"], b["first_beat_s"]))["versions"]["song"]; O.append(dict(q=p.stem, singer=singer, song=int(p.stem.split("_")[3]), on=[float(n["on"]) for n in N], off=[float(n["off"]) for n in N], semis=[69 + float(n["cents"]) / 100 for n in N], app=[int(n["midi"]) for n in tune], key=(int(k["key_pc"]), k["mode"]), sure=bool(g["sure_key"])))
    (OUT / f"read_{singer}.json").write_text(json.dumps(O)); print(singer, len(O), "read", flush=True)

def rank(o): c, on = np.array(o["semis"]), np.array(o["on"]); return sorted((line_up(c, on, T, False)[0], i) for i, T in tunes().items())

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "read": read(sys.argv[2])
