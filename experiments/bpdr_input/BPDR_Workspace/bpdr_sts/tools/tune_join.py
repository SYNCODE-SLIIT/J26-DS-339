"""Is a second take put in at the right place and height? Rule in PLAN.md (TUNE HELPER, step 2). python tools/tune_join.py
The second take is ANOTHER person really singing the same song (other height, other speed), a hard stand-in for a hum by the same person."""
from tune_check import *
from tune_helper import join as J
def one(a):
    who, song, other = a; x, z = sound(D / who / "sing" / f"{song}.wav"), sound(D / other / "sing" / f"{song}.wav"); sr = 22050; A, B = phones(D / who / "sing" / f"{song}.txt"), phones(D / other / "sing" / f"{song}.txt"); M = [(i + k, j + k) for i, j, n in difflib.SequenceMatcher(None, [q[0] for q in A], [q[0] for q in B], autojunk=False).get_matching_blocks() for k in range(n)]; rng = np.random.default_rng([ord(c) for c in who + song + other]); out = []
    for _ in range(200):
        if len(out) == 2: break
        t = rng.uniform(A[0][1] + 5, A[-1][2] - 6); near = lambda t: min(range(len(M)), key=lambda k: abs(A[M[k][0]][1] - t)); k0, k1, k2 = near(t - J.LEAD), near(t), near(t + rng.uniform(2.5, 4)); a0, a1, a2 = (A[M[k][0]][1] for k in (k0, k1, k2)); b0, b1, b2 = (B[M[k][1]][1] for k in (k0, k1, k2))
        if not (2 < a1 - a0 < 3 and 2 < a2 - a1 < 5 and .5 < (b1 - b0) / (a1 - a0) < 2 and 1.5 < b2 - b1 < 8): continue
        hum = z[int((b0 - .3) * sr) if b0 > .3 else 0: int(b2 * sr)]; true = b1 - max(0, b0 - .3); ca, cb = J.pitch(x[int(a0 * sr): int(a2 * sr)]), J.pitch(hum); d = []
        for i, j in M[k0:k2]:
            if A[i][0] in {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}:
                p, q = (c[max(0, int((s - o) * 100)): max(1, int((e - o) * 100))] for c, (_, s, e), o in ((ca, A[i], a0), (cb, B[j], max(0, b0 - .3))))
                if np.isfinite(p).sum() > 4 and np.isfinite(q).sum() > 4: d.append(np.nanmedian(q) - np.nanmedian(p))
        if len(d) < 4 or np.percentile(np.abs(np.array(d) - np.median(d)), 75) > 1: continue           # the two people really sing the same notes here
        lead = x[int((a1 - J.LEAD) * sr): int(a1 * sr)]; r = J.locate(lead, hum); late = z[int(max(0, b1) * sr): int(b2 * sr)]; no_lead = J.locate(lead, late)["distance"]; w = z[int(max(0, b2 + 8) * sr): int(max(0, b2 + 8 + len(hum) / sr) * sr)]; bad_d = J.locate(lead, w)["distance"] if len(w) > 3 * sr else None; bad = None if bad_d is None else bad_d <= J.MATCH; out.append(dict(who=who, song=song, other=other, shift=r["shift"] - np.median(d), entry=r["entry"] - true, ok=r["ok"], distance=r["distance"], wrong_ok=bad, wrong_distance=bad_d, no_lead=no_lead, spread=float(np.nanstd(J.pitch(lead))), true_shift=float(np.median(d)), plain=J.LEAD + .3 - true))
    return out
if __name__ == "__main__":
    S = {}
    for p in sorted(D.glob("*/sing/*.wav")): S.setdefault(p.stem, []).append(p.parent.parent.name)
    P = [(a, s, b) for s, W in S.items() for a in W for b in W if a != b]; o = np.random.default_rng(0).permutation(len(P)); P = [P[i] for i in (o[60:120] if "confirm" in sys.argv else o[:60])]
    with ProcessPoolExecutor(3) as E: Q = [q for r in E.map(one, P) for q in r]
    (O / ("join_confirm.json" if "confirm" in sys.argv else "join.json")).write_text(json.dumps(Q)); ok = [q for q in Q if q["ok"]]; A = lambda k, z=ok: np.array([q[k] for q in z]); W = [q["wrong_ok"] for q in Q if q["wrong_ok"] is not None]
    print(len(Q), "joins from", len({(q["who"], q["song"], q["other"]) for q in Q}), "pairs | taken", round(100 * len(ok) / len(Q)), "% | of those: height within .7 semitone", round(100 * np.mean(np.abs(A("shift")) <= .7)), "% | start within .3 s", round(100 * np.mean(np.abs(A("entry")) <= .3)), "%, typical", round(float(np.median(np.abs(A("entry")))), 2), "s | a take of the WRONG place accepted", round(100 * np.mean(W)), "% of", len(W)); print("without matching: height right", round(100 * np.mean(np.abs(A("true_shift", Q)) <= .7)), "% start within .3 s", round(100 * np.mean(np.abs(A("plain", Q)) <= .3)), "%")
    r, b, n = A("distance", Q), np.array([q["wrong_distance"] for q in Q if q["wrong_distance"] is not None]), A("no_lead", Q)
    for t in (.3, .4, .5, .6, .7, .8, 1.): print("limit", t, "right taken", round(100 * np.mean(r <= t)), "| wrong place", round(100 * np.mean(b <= t)), "| hummed only the missing bit", round(100 * np.mean(n <= t)))
