"""Sings spoken words on notes so that the words stay clear: nothing between two vowels is left out, consonants keep their spoken speed, only the vowels are stretched.
Three ways to make the sound: "world" (all by WORLD), "mix" (WORLD, but every voiceless consonant is the person's real sound), "psola" (Praat's overlap-add)."""
from __future__ import annotations
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
SR = 22050; H = .005

def time_map(syl: Sequence[Dict[str, float]], notes: Sequence[Dict[str, Any]], end: float) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    """points (new time, spoken time); the vowel of syllable i starts at note i. Also the vowels in new time"""
    T, S, V = [], [], []; first = min(.25, max(.04, syl[0]["v0"] - syl[0]["on"] + .03), notes[0]["onset_s"]); T.append(notes[0]["onset_s"] - first); S.append(max(0., syl[0]["v0"] - first))
    for i, (s, k) in enumerate(zip(syl, notes)):
        a = k["onset_s"]; v0, v1 = s["v0"], max(s["v1"], s["v0"] + .03); T.append(a); S.append(v0); last = i + 1 == len(notes)
        if last: tail = min(.25, max(.05, s["off"] + .05 - v1), end - v1); z = max(a + .1, a + k["duration_s"] - .5 * tail); T += [z, z + tail]; S += [v1, v1 + tail]; V.append((a, z)); break
        b = notes[i + 1]["onset_s"]; nv = syl[i + 1]["v0"]; rest = a + k["duration_s"]; coda, lead = max(.02, min(.25, s["off"] + .03 - v1)), max(.03, min(.25, nv - syl[i + 1]["on"] + .02)); between = max(.02, nv - v1); pause = b - rest > .12 or between > coda + lead + .12
        if pause: need = coda + lead
        else: need, coda = between, between; lead = 0.
        room = max(.06, min(.5 * (b - a), .14)); shrink = min(1., max(.02, b - a - room) / need)                                        # a short note: first the vowel gives way, then the consonants
        if pause:
            z = min(max(a + room, rest - coda * shrink), b - need * shrink); T += [z, z + coda * shrink, b - lead * shrink]; S += [v1, v1 + coda, nv - lead]; V.append((a, z))
        else: z = b - need * shrink; T.append(z); S.append(v1); V.append((a, z))
    T, S = np.array(T), np.array(S); T = np.maximum.accumulate(T + np.arange(len(T)) * 1e-6); return T, S, V

def pitch_line(notes: Sequence[Dict[str, Any]], g: np.ndarray) -> np.ndarray:
    p = np.full(len(g), notes[0]["midi"], float)
    for k in notes:
        p[g >= k["onset_s"] - .03] = k["midi"]
        for at, m in k.get("steps", ()): p[g >= at - .02] = m
        held = k["steps"][-1][0] if k.get("steps") else k["onset_s"]; z = k["onset_s"] + k["duration_s"]
        if z - held >= .55: u = (g > held + .25) & (g < z); p[u] += .25 * np.clip((g[u] - held - .25) / .3, 0, 1) * np.sin(2 * np.pi * 5.4 * (g[u] - held))
    w = np.hanning(13); return np.convolve(np.pad(p, 6, mode="edge"), w / w.sum(), "valid")

def sing(w: Any, syl: Sequence[Dict[str, float]], notes: Sequence[Dict[str, Any]], total: float, how: str = "mix") -> np.ndarray:
    """w: hum_tune.Words"""
    import pyworld as pw
    x, tp, sf, sp, ap = w.voice; T, S, V = time_map(syl, notes, len(x) / SR); g = np.arange(int(total / H) + 1) * H; live = (g >= T[0]) & (g <= T[-1]); src = np.interp(g, T, S); p = pitch_line(notes, g); hz = 440 * 2 ** ((p - 69) / 12)
    # a pause in the tune is silent: the jump from one spoken place to another happens there
    speed = np.r_[np.diff(src) / H, 1.]; jump = live & (speed > 3.); live &= ~jump; level = np.array([np.sqrt(np.mean(x[int(s["v0"] * SR):max(int(s["v1"] * SR), int(s["v0"] * SR) + 64)] ** 2) + 1e-10) for s in syl]); even = np.clip((np.median(level) / level) ** .5, .6, 2.); on = np.array([k["onset_s"] for k in notes]); G = np.interp(g, on, even[:len(on)]); f = np.hanning(9); G = np.convolve(np.pad(G * live, 4, mode="edge"), f / f.sum(), "valid")
    if how == "psola":
        import parselmouth as pm
        from parselmouth.praat import call
        m = call(pm.Sound(x, SR), "To Manipulation", .005, 65, 600); keep = np.flatnonzero(np.r_[True, np.diff(S) > 1e-4]); out = np.zeros(int(total * SR) + SR)
        for a, b, c, d in zip(T[:-1], T[1:], S[:-1], S[1:]):
            if d - c < .008 or (d - c) / max(b - a, 1e-6) > 3: continue
            pad = .02; c0, d0 = max(0., c - pad), min(len(x) / SR, d + pad); r = (b - a) / (d - c); q = call(m, "Extract part", c0, d0, "no") if False else None; z = pm.Sound(x[int(c0 * SR):int(d0 * SR)], SR)
            if z.duration < .1: z = pm.Sound(np.pad(z.values[0], int(.05 * SR)), SR); c0 -= .05
            n = call(z, "To Manipulation", .005, 65, 600); pt = call("Create PitchTier", "p", 0, z.duration); [call(pt, "Add point", t - c0, float(np.interp(a + (t - c) * r, g, hz))) for t in np.linspace(c, d, max(2, int((d - c) / .01)))]; call([pt, n], "Replace pitch tier"); dt = call("Create DurationTier", "d", 0, z.duration); call(dt, "Add point", z.duration / 2, float(r)); call([dt, n], "Replace duration tier"); y = call(n, "Get resynthesis (overlap-add)").values[0]; lead = int((c - c0) * r * SR); y = y[max(0, lead - 220): lead + int((b - a) * SR) + 220]; e = np.minimum(1, np.minimum(np.arange(len(y)) + 1, len(y) - np.arange(len(y))) / 220); i = max(0, int(a * SR) - 220); k = min(len(y), len(out) - i); out[i:i + k] += (y * e)[:k]
        y = out[:int(total * SR)]; return y * np.interp(np.arange(len(y)) / SR, g, G)
    j = np.clip(src / H, 0, len(tp) - 1.001); lo = j.astype(int); fr = (j - lo)[:, None]; voiced = live & (sf[np.round(j).astype(int)] > 0); A = np.clip((1 - fr) * ap[lo] + fr * ap[lo + 1], 1e-6, 1 - 1e-6); E = np.exp((1 - fr) * np.log(sp[lo] + 1e-16) + fr * np.log(sp[lo + 1] + 1e-16)) * (G ** 2)[:, None] + 1e-16
    y = pw.synthesize(np.where(voiced, hz, 0.), np.ascontiguousarray(E), np.ascontiguousarray(A), SR, H * 1000)[:int(total * SR)]; y = np.pad(y, (0, int(total * SR) - len(y)))
    if how == "mix":
        dry = np.zeros(len(y)); m = np.zeros(len(y)); q = live & ~voiced; e = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if b - a < 3: continue
            i, k = int(a * H * SR), min(len(y), int(b * H * SR)); c = src[a]; d = src[b - 1] + H; at = int(c * SR); n = k - i; z = x[at: at + int((d - c) * SR)]
            if len(z) < 64: continue
            if len(z) > n: z = np.r_[z[: n // 2], z[len(z) - (n - n // 2):]]                                # keep its start and its end
            z = np.pad(z, (0, max(0, n - len(z)))); f = np.minimum(1, np.minimum(np.arange(n) + 1, n - np.arange(n)) / 90); dry[i:k] = z * f; m[i:k] = f
        y = y * (1 - m) + dry * np.interp(np.arange(len(y)) / SR, g, G)
    return y
