"""Can spoken words be moved onto notes and still sound acceptable, and does the next reader hear those notes? Rule in PLAN.md (SUGGESTED TUNES). python tools/idea_sound.py"""
from tune_check import *
sys.path.insert(0, str(R.parent / "component1"))
import pyworld as pw
from tune_helper.join import pitch, loud
VOWELS = {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}; SR = 22050; H = .005; TWO = "two" in sys.argv; OUT = R / ("results/idea_sound2" if TWO else "results/idea_sound")
def say_on_notes(x, seg, notes, length):
    """x: spoken sound; seg: its pieces (start, end, vowel?); notes: semitone (69 = A4) for each vowel; length: new length of every piece in seconds"""
    y = np.ascontiguousarray(np.asarray(x, np.float64)); f, t = pw.harvest(y, SR, f0_floor=65, f0_ceil=700, frame_period=H * 1000); sp, ap = pw.cheaptrick(y, f, t, SR), pw.d4c(y, f, t, SR); old = np.r_[seg[0][0], [s[1] for s in seg]]; new = np.r_[0, np.cumsum(length)]; g = np.arange(0, new[-1], H); src = np.interp(g, new, old); i = np.clip((src / H).round().astype(int), 0, len(f) - 1)
    c = [(new[k] + new[k + 1]) / 2 for k, s in enumerate(seg) if s[2]]; edge = [(a + b) / 2 for a, b in zip([new[k + 1] for k, s in enumerate(seg) if s[2]][:-1], [new[k] for k, s in enumerate(seg) if s[2]][1:])]; n = np.array(notes, float)[np.searchsorted(edge, g)]; w = np.hanning(17); n = np.convolve(np.pad(n, 8, mode="edge"), w / w.sum(), "valid")          # an 80 ms glide between notes
    own = np.where(f > 0, 12 * np.log2(np.maximum(f, 1) / 440) + 69, np.nan); own = own[i]; v = np.isfinite(own); lp = np.convolve(np.pad(np.where(v, np.nan_to_num(own), np.nanmedian(own)), 20, mode="edge"), np.ones(41) / 41, "valid"); n = n + np.where(v, np.clip(.2 * (own - lp), -.25, .25), 0); hz = np.where(v, 440 * 2 ** ((n - 69) / 12), 0.)
    return pw.synthesize(hz, np.ascontiguousarray(sp[i]), np.ascontiguousarray(ap[i]), SR, H * 1000)[: int(new[-1] * SR)], [(new[k], new[k + 1]) for k, s in enumerate(seg) if s[2]]
def steps(seg, before, after):
    """second test: new piece lengths, with the rhythm taken only from the singing before and after"""
    from component1.handover import listen
    d = np.concatenate([np.diff(listen(z)["notes"][:, 0]) for z in (before, after)]); d = d[(d > .12) & (d < 1.2)]; u = float(np.clip(np.median(d), .22, .6)); L = np.array([e - s for s, e, _ in seg]); v = [k for k, s in enumerate(seg) if s[2]]; ends = v[1:] + [len(seg)]; whole = np.array([L[a:b].sum() for a, b in zip(v, ends)]); n = np.where(whole > 1.6 * np.median(whole), 2, 1); n[-1] = 2; out = L.copy()
    for a, b, k in zip(v, ends, n): out[a] = max(.08, k * u - L[a + 1:b].sum())
    return out, u
def one(a):
    if TWO: import faulthandler; faulthandler.dump_traceback_later(50, exit=False)
    from component1.handover import next_reader
    who, song = a; S, Q = (D / who / k / f"{song}.wav" for k in ("sing", "read")); x, r = sound(S), sound(Q); A, B = phones(S.with_suffix(".txt")), phones(Q.with_suffix(".txt")); P = pitch(x) + 69; rng = np.random.default_rng([ord(c) for c in who + song]); BL = [b for b in difflib.SequenceMatcher(None, [q[0] for q in A], [q[0] for q in B], autojunk=False).get_matching_blocks() if b.size >= 14]; rng.shuffle(BL)
    for i, j, n in BL:
        for k0 in rng.permutation(max(1, n - 12))[:12]:
            k1 = next((k for k in range(k0 + 6, n) if B[j + k][2] - B[j + k0][1] > 2.2), None)
            if k1 is None: continue
            a0, a1, b0, b1 = A[i + k0][1], A[i + k1][2], B[j + k0][1], B[j + k1][2]; m = [np.nanmedian(P[int(s * 100): int(e * 100) + 1]) if np.isfinite(P[int(s * 100): int(e * 100) + 1]).sum() > 4 else np.nan for ph, s, e in A[i + k0: i + k1 + 1] if ph in VOWELS]
            if not (4 < a0 and a1 < len(x) / SR - 4 and 2 < a1 - a0 < 7 and len(m) >= 5 and np.isfinite(m).all() and len(set(np.round(m))) >= 3): continue
            seg = []; pos = b0
            for ph, s, e in B[j + k0: j + k1 + 1]:
                if s > pos + .02: seg.append((pos, s, False))
                seg.append((max(pos, s), e, ph in VOWELS)); pos = e
            L = np.array([e - s for s, e, _ in seg]); vow = np.array([v for *_, v in seg]); goal = min(1.6, max(1, (a1 - a0) / (b1 - b0))) * L.sum(); easy = np.where(vow, L * max(1, (goal - L[~vow].sum()) / L[vow].sum()), L); sung = iter([e - s for ph, s, e in A[i + k0: i + k1 + 1] if ph in VOWELS]); real = np.array([next(sung) if v else l for v, l in zip(vow, L)]); notes = np.round(m); before, after = x[int((a0 - 4) * SR): int(a0 * SR)], x[int(a1 * SR): int((a1 + 4) * SR)]; res = dict(who=who, song=song)
            if TWO: easy, res["step"] = steps(seg, before, after)
            name = f"{who}_{song}"
            def put(z, tag):
                z = z / loud(z) * loud(x); n = int(.03 * SR); q = np.linspace(0, 1, n); y = before.copy()
                for p in (z, after): y = np.r_[y[:-n], y[-n:] * (1 - q) + p[:n] * q, p[n:]]
                sf.write(OUT / f"{name}_{tag}.wav", y / max(1, np.abs(y).max() / .95) * .9, SR); return y
            put(r[int(b0 * SR): int(b1 * SR)], "spoken")
            for tag, ln in (("beat" if TWO else "easy", easy), ("real", real)):
                z, V = say_on_notes(r, seg, notes, ln); N = next_reader(put(z, tag)); off = 4 - .03; g = np.concatenate([np.arange(s + .03, e - .02, .01) + off for s, e in V]); want = np.concatenate([[q] * len(np.arange(s + .03, e - .02, .01)) for (s, e), q in zip(V, notes)]); got = np.full(len(g), np.nan)
                for o, d, q in N: got[(g >= o) & (g < o + d)] = q
                res[tag] = [round(float(100 * np.mean(got == want)), 1), round(float(100 * np.mean(np.abs(got - want) <= 1)), 1), round(float(ln.sum()), 1)]
            y = put(x[int(a0 * SR): int(a1 * SR)], "sung"); N = next_reader(y); g, want = [], []
            for (ph, s, e), q in zip([p for p in A[i + k0: i + k1 + 1] if p[0] in VOWELS], notes): t = np.arange(s + .03, e - .02, .01) - a0 + 4 - .03; g += list(t); want += [q] * len(t)
            g = np.array(g); got = np.full(len(g), np.nan)
            for o, d, q in N: got[(g >= o) & (g < o + d)] = q
            res["sung"] = round(float(100 * np.mean(got == np.array(want))), 1); return res
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); J = {}
    for p in sorted(D.glob("*/sing/*.wav")): J.setdefault(p.parent.parent.name, []).append(p.stem)
    Z = []
    with ProcessPoolExecutor(2) as E:
        for z in E.map(one, [(w, s[(k + (1 if TWO else 0)) % len(s)]) for k, (w, s) in enumerate(sorted(J.items()))]):
            if z: Z.append(z); print(z, flush=True)
    (OUT / "result.json").write_text(json.dumps(Z, indent=1))
    for t in ("beat" if TWO else "easy", "real"): print(t, "right semitone", round(np.mean([z[t][0] for z in Z]), 1), "within one", round(np.mean([z[t][1] for z in Z]), 1), "people", len(Z))
    print("real singing itself", round(np.mean([z["sung"] for z in Z]), 1))
