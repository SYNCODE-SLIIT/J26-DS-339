"""The person's own voice, sung better: right notes, on the beat, even loudness, soft harmony voices, a room and a band. No other voice is used and nothing is trained.
WORLD (pyworld) takes the voice apart and puts it together again; that is a tool by others."""
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt, sosfiltfilt

from .hum_tune import MAJOR, MINOR, Q, pick_chords, read_hum
from .song_maker import band

F_S = .005                                                             # one frame: 5 ms
KEEP, HOLD_VIBRATO = .6, .55                                           # share of the natural fast movement kept; notes longer than this (s) get a gentle vibrato if they have none


def smooth(y: np.ndarray, n: int) -> np.ndarray:
    n = max(3, int(n) | 1); w = np.hanning(n + 2)[1:-1]; return np.convolve(np.pad(y, n // 2, mode="edge"), w / w.sum(), "valid")


def harmony(midi: Sequence[int], beats: Sequence[float], length: Sequence[float], key: int, mode: str, chords: Sequence[Tuple[float, float, int, str]]) -> Tuple[List[int], List[int]]:
    """One voice above and one below the tune. Always in the key, on a chord note when the tune note is long or on a strong beat, 3 to 9 semitones away, so they never cross the tune."""
    scale = {(key + s) % 12 for s in (MAJOR if mode == "major" else MINOR)}; up, down = [], []
    for m, b, n in zip(midi, beats, length):
        c = chords[min(int(max(0.0, b) // 4), len(chords) - 1)]; tones = {(key + c[2] + i) % 12 for i in Q[c[3]]}; strong = n >= 1 or b % 2 < .1
        def near(way: int, last: List[int]) -> int:
            can = [m + way * d for d in range(3, 10) if (m + way * d) % 12 in (tones if strong else scale | tones)]; return min(can, key=lambda k: abs(k - m) + (.35 * abs(k - last[-1]) if last else 0))
        up.append(near(1, up)); down.append(near(-1, down))
    return up, down


def _steady(cents: np.ndarray, near: np.ndarray) -> np.ndarray:
    """fast natural movement only: the slow part (wrong pitch, sliding, wobble) is taken out"""
    return np.where(near, np.clip(cents - smooth(cents, .2 / F_S), -60, 60), 0.0)


def _even(y: np.ndarray, sr: int) -> np.ndarray:
    """a gentle compressor: loud parts down, quiet parts up a little"""
    e = np.sqrt(smooth(y ** 2, int(.05 * sr)) + 1e-10); top = np.percentile(e, 95); db = 20 * np.log10(e / top + 1e-6); g = np.where(db > -18, -(db + 18) * .45, 0.0); return y * 10 ** (smooth(g, int(.03 * sr)) / 20)


def _tone(y: np.ndarray, sr: int) -> np.ndarray:
    """less rumble, less mud, a little air"""
    y = sosfilt(butter(2, 90, "high", fs=sr, output="sos"), y); mud = sosfilt(butter(2, [220, 420], "band", fs=sr, output="sos"), y); air = sosfilt(butter(2, min(6000, .4 * sr), "high", fs=sr, output="sos"), y); return y - .18 * mud + .25 * air


def _room(l: np.ndarray, r: np.ndarray, sr: int, wet: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.arange(int(1.4 * sr)) / sr; out = []
    for i, (a, b) in enumerate(((l, r), (r, l))):
        ir = np.random.default_rng(3 + i).standard_normal(len(t)) * np.exp(-t * 5.0) * np.clip((t - .022) / .01, 0, 1); ir = sosfilt(butter(1, [250, 5500], "band", fs=sr, output="sos"), ir); ir /= np.sqrt((ir ** 2).sum()); out.append(a + wet * fftconvolve(.7 * a + .3 * b, ir)[:len(a)])
    return out[0], out[1]


def polish(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, notes: Sequence[Dict[str, float]], key_hint: Optional[Tuple[int, str]] = None, beat_hint: Optional[Tuple[float, float]] = None, harmonies: bool = True) -> Dict[str, Any]:
    """Returns song (stereo), voice (the better voice alone, mono) and what was changed. The sung notes, chords, harmony and band all come from one reading in one key."""
    import pyworld as pw
    r = read_hum(notes, key_hint=key_hint, beat_hint=beat_hint); sec = 60 / r["tempo_bpm"]; tune, time = r["versions"]["song"], r["versions"]["clean"]; ch = pick_chords(tune, r["key_pc"], r["mode"]); midi = np.array([n["midi"] for n in tune]); on = np.array([n["on"] for n in notes]); off = np.array([n["off"] for n in notes])
    bar = 4 * sec; intro = bar if bar < 3.2 else bar / 2; a = intro + np.array([n["beat"] for n in time]) * sec; z = a + np.array([n["beats"] for n in time]) * sec; tail = min(.35, max(.05, len(x) / sr - off[-1] - .01)); lead = min(.18, on[0]); total = intro + 4 * len(ch) * sec + 1.8
    # where in the recording each moment of the result comes from
    kt, ks = [a[0] - lead, a[0]], [on[0] - lead, on[0]]
    for i in range(len(on)):
        end = max(a[i] + .06, min(z[i], a[i + 1] if i + 1 < len(on) else z[i])); src = max(on[i] + .04, off[i])
        if i + 1 < len(on):
            if on[i + 1] - off[i] > .12 and a[i + 1] - end > .06: kt += [end]; ks += [min(src, on[i + 1] - .05)]      # a real pause stays a pause
            kt += [a[i + 1]]; ks += [on[i + 1]]
        else: kt += [end, end + tail]; ks += [src, src + tail]
    kt = np.maximum.accumulate(np.array(kt) + np.arange(len(kt)) * 1e-6); n = int(total / F_S) + 1; ot = np.arange(n) * F_S; where = np.interp(ot, kt, ks); live = (ot >= kt[0]) & (ot <= kt[-1])
    y = np.ascontiguousarray(sosfiltfilt(butter(2, 70, "high", fs=sr, output="sos"), np.asarray(x, np.float64))); tp = np.arange(int(len(y) / sr / F_S) + 1) * F_S; v = np.asarray(voiced, bool) & np.isfinite(f0) & (np.nan_to_num(f0) > 0); src = np.interp(tp, t[v], np.asarray(f0, float)[v]); near = np.interp(tp, t, v.astype(float)) > .5; sf = np.where(near, src, 0.0); sp, ap = pw.cheaptrick(y, sf, tp, sr), pw.d4c(y, sf, tp, sr)
    move = _steady(1200 * np.log2(src / 440), near); j = np.clip(where / F_S, 0, len(tp) - 1.001); lo = j.astype(int); fr = (j - lo)[:, None]; S = np.exp((1 - fr) * np.log(sp[lo] + 1e-16) + fr * np.log(sp[lo + 1] + 1e-16)); A = np.clip((1 - fr) * ap[lo] + fr * ap[lo + 1], 1e-6, 1 - 1e-6); sung = live & near[np.round(j).astype(int)]
    which = np.clip(np.searchsorted(a - .03, ot, "right") - 1, 0, len(a) - 1); loud = np.array([np.sqrt(np.mean(y[int(p * sr):max(int(q * sr), int(p * sr) + 64)] ** 2) + 1e-10) for p, q in zip(on, off)]); even = np.clip((np.median(loud) / loud) ** .5, .5, 2.0); g = smooth(np.where(live, even[which], 0.0), .04 / F_S)

    def sing(m: np.ndarray, own: float, late: float, off_cents: float, rate: float) -> np.ndarray:
        p = smooth(np.asarray(m, float)[which], .07 / F_S) * 100 - 6900 + off_cents + own * move[lo]
        for i in range(len(a)):                                        # long notes: a gentle vibrato that grows, only when the person made none
            if z[i] - a[i] >= HOLD_VIBRATO:
                k = (ot >= a[i]) & (ot < z[i]); w = move[lo[k]]
                if len(w) and np.std(w) < 14: u = np.clip((ot[k] - a[i] - .28) / .35, 0, 1); p[k] += 20 * u * np.sin(2 * np.pi * rate * (ot[k] - a[i]))
        q = pw.synthesize(np.where(sung, 440 * 2 ** (p / 1200), 0.0), np.ascontiguousarray(S * (g ** 2)[:, None] + 1e-16), np.ascontiguousarray(A), sr, F_S * 1000)[:int(total * sr)]; q = np.pad(q, (0, int(total * sr) - len(q))); d = int(late * sr); return np.r_[np.zeros(d), q[:len(q) - d]] if d else q
    rms = lambda q: float(np.sqrt(np.mean(q[np.abs(q) > .02 * np.abs(q).max() + 1e-9] ** 2) + 1e-12)); main = _tone(_even(sing(midi, KEEP, 0, 0, 5.4), sr), sr); main *= .11 / rms(main); L, Rr = main.copy(), main.copy(); used = []
    if harmonies:
        up, down = harmony(midi, [q["beat"] for q in tune], [q["beats"] for q in tune], r["key_pc"], r["mode"], ch); half = intro + 4 * (len(ch) // 2) * sec; fade = np.clip((np.arange(len(main)) / sr - half + .3) / .6, 0, 1) if len(ch) > 2 else np.ones(len(main))      # the harmony comes in for the second half
        for m, late, cents, rate, (l, q) in ((up, .017, 5, 5.1, (.30, .62)), (down, .024, -6, 5.7, (.62, .30))): h = _tone(_even(sing(np.array(m), .3, late, cents, rate), sr), sr); h *= .11 / rms(h) * fade * .42; L += l * h * 1.4; Rr += q * h * 1.4
        used = [up, down]
    L, Rr = _room(L, Rr, sr, .14); first = ch[0]; pre = intro / sec; music = band([(-pre, pre, first[2], first[3])] + list(ch) + [(4.0 * len(ch), 1.0, 0, "m" if r["mode"] == "minor" else "M")], 48 + r["key_pc"], sec, intro, total, sr, r["mode"] == "minor"); music = np.pad(music, (0, max(0, len(main) - len(music))))[:len(main)]; music *= .06 / rms(music); d = int(.011 * sr); wide = np.r_[np.zeros(d), music[:-d]]
    song = np.stack([L + .85 * music + .25 * wide, Rr + .85 * music - .25 * wide], 1); end = int(1.2 * sr); song[-end:] *= np.linspace(1, 0, end)[:, None] ** 2; song *= min(4.0, .9 / np.abs(song).max()); song = np.tanh(song * 1.15) / np.tanh(1.15 * .9) * .9; song *= min(1, .95 / np.abs(song).max())
    c = np.array([q["cents"] for q in notes]); return dict(song=song.astype(np.float32), voice=(main * min(1, .9 / np.abs(main).max())).astype(np.float32), key_pc=r["key_pc"], mode=r["mode"], tempo_bpm=round(r["tempo_bpm"], 1), notes=len(notes), target=dict(start=a, end=z, midi=midi), harmony=used, moved_cents=np.abs(100. * (midi - 69) - c), moved_ms=1000 * np.abs((a - a[0]) - (on - on[0])),
                chords=[dict(start_s=round(intro + b * sec, 3), end_s=round(intro + (b + q) * sec, 3), root_pc=(r["key_pc"] + k) % 12, quality="min" if m == "m" else "maj") for b, q, k, m in ch])
