"""Safe Notes on the listen page: the same music twice, once in full and once without the notes that are probably wrong. Rules in PLAN.md (SAFE NOTES).
A note is left out when its chance of lying outside the singer's key, over ALL keys the Key Judge thinks possible, is above CUT.
This is version A (the page's own chords, notes left out by risk), so that the two versions differ in nothing else.  python tools/safe_mix.py = how CUT was found"""
import numpy as np, torch
from bpdr_sts import hum_tune as HT, key_judge as K, reader_app, song_maker as SM
SOFTER = 1.7    # frozen temperature from the Jamendo pieces
CUT = .365      # keeps 85% of the notes on the 165 Jamendo pieces; half of the pieces lose nothing
CLASS = np.array([(k + 3 * (m == "minor")) % 12 for k, m in K.KEYS]); SCALE = np.array([[(n - c) % 12 in SM.MAJOR for n in range(12)] for c in range(12)], float)

@torch.no_grad()
def risk(notes):
    """12 numbers: how likely each note name is outside the key. notes: on, off, cents above A440 (as sung)"""
    N = list(notes)[: reader_app.MOST_NOTES]; c = np.mean([torch.softmax(m(torch.from_numpy(K.views(N))[None], torch.ones(1, len(N))), 1)[0].numpy() for m in reader_app.load().keys], 0); q = (np.array([c[CLASS == i].sum() for i in range(12)]) + 1e-6) ** (1 / SOFTER); return 1 - (q / q.sum()) @ SCALE

def band(chords, tonic, beat_s, at_s, total_s, sr, sad, keep):
    """song_maker.band, but a chord note can be silent. keep: one set of kept steps (0, 3 or 4, 7) for each chord. With all kept it is the same sound (tested)."""
    out = np.zeros(int(total_s * sr) + sr); empty = SM.band([(b, n, r, q) for b, n, r, q in chords], tonic, beat_s, at_s, total_s, sr, sad).astype(np.float64)
    def add(at, y):
        a = int(at * sr)
        if 0 <= a < len(out): y = y[: len(out) - a]; out[a:a + len(y)] += y
    def pluck(midi, dur, g, dark=1.): t = np.arange(int(dur * sr)) / sr; f = 440 * 2 ** ((midi - 69) / 12); return g * sum(np.sin(2 * np.pi * f * h * (1 + .0004 * h * h) * t) * np.exp(-t * (1.3 + 1.1 * h * dark)) / h ** 1.4 for h in range(1, 7)) * np.minimum(1, t / .004) * np.minimum(1, (dur - t) / .05)
    low = 36 + (tonic - 36) % 12
    for (b, n, r, q), k_ in zip(chords, keep):          # the left-out notes are made alone and taken away from the full music
        root = low + r - (12 if low + r > 47 else 0); tri = sorted((55 + (tonic + r + i - 55) % 12, i) for i in SM.Q[q])
        if 0 not in k_: add(at_s + b * beat_s, pluck(root, min(n, 4) * beat_s, .26, .6))
        for k in range(int(n * 2)):
            at = at_s + (b + k / 2) * beat_s
            if k % 4 == 0: [add(at + .012 * j, pluck(m, 1.9 * beat_s, .085)) for j, (m, i) in enumerate(tri) if i not in k_]
            elif tri[k % 3][1] not in k_: add(at, pluck(tri[k % 3][0] + (12 if k % 4 == 2 else 0), 1.2 * beat_s, .055))
    return (empty - out[: len(empty)]).astype(np.float32)

def plan(notes, key, beat, tune):
    """the page's chords for this key and which of their notes stay"""
    N = [dict(n, cents=n["cents"] + 100 * tune) for n in notes]; r = HT.read_hum(N, key_hint=key, beat_hint=beat); ch = HT.pick_chords(r["versions"]["song"], r["key_pc"], r["mode"]); bad = risk(notes); keep = [{i for i in SM.Q[q] if bad[(r["key_pc"] + k + i) % 12] <= CUT} for _, _, k, q in ch]
    return N, r, ch, keep, bad

def two(x, sr, notes, key, beat, tune=0.):
    """full and safe music under the same voice, every other thing equal (also the loudness of the notes that stay)"""
    N, r, ch, keep, bad = plan(notes, key, beat, tune); sec = 60 / r["tempo_bpm"]; first = N[0]["on"] - r["versions"]["close"][0]["beat"] * sec; wait = max(0., -first); start = first + wait; every = sum(len(SM.Q[c[3]]) for c in ch); left = every - sum(map(len, keep))
    v = np.concatenate([np.zeros(int(wait * sr)), np.asarray(x, float)]); total = max(len(v) / sr, start + 4 * len(ch) * sec) + 1.; v = np.pad(v, (0, max(0, int(total * sr) - len(v))))[: int(total * sr)]; on = np.abs(v) > .02 * np.abs(v).max(); rms = lambda y: float(np.sqrt(np.mean(np.square(y)) + 1e-12)); fit = lambda m: np.pad(m[: len(v)], (0, max(0, len(v) - len(m))))
    a = (ch, 48 + r["key_pc"] - tune, sec, start, total, sr, r["mode"] == "minor"); full, safe = fit(SM.band(*a)), fit(band(*a, keep)); g = .05 / rms(full); f, s = (v * (.1 / rms(v[on])) + m * g for m in (full, safe)); down = min(1., .93 / max(np.abs(f).max(), np.abs(s).max()))
    return dict(full=(f * down).astype(np.float32), safe=(s * down).astype(np.float32), left_out=left, notes=every)

if __name__ == "__main__":
    import safe_notes as S
    B, changed = [], []; P = S.pieces()
    for r in P: q = S.soft(r["p"], SOFTER); C, _ = S.chords(r["W"], np.eye(12)[q.argmax()]); r["b"] = (1 - q @ SCALE)[C]; B.append(r["b"].ravel())
    cut = float(np.quantile(np.concatenate(B), .85)); L = np.array([np.mean(b > cut) for b in B]); print("CUT", round(cut, 3), "| kept", round(1 - np.mean(np.concatenate(B) > cut), 3), "| pieces with nothing left out", round(100 * np.mean(L == 0)), "%, with more than a third left out", round(100 * np.mean(L > 1 / 3)), "%")
