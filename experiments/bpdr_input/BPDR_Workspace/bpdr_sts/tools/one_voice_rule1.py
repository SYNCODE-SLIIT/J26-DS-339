"""Completes rule 1: intervals over people for the kind of voice, and the exact edge for the key of hums."""
from one_voice import *
L, g = BP.load(); FO = BP.folds(L, g); held = sorted(set(FO[0][0]) | set(FO[1][0])); BPD = BP.D
def there(p, a, k): m = sf.info(p); return not (m.duration - (9 if k == 0 else 20) <= 0 and a)
J = [(BPD / f"{L[i]['k']}.wav", a, 2, L[i]["who"]) for i in held for a in range(3)] + [(BPD.parent / "LyricsWav" / f"{L[i]['k']}_lyrics.wav", a, 0, L[i]["who"]) for i in held for a in range(2)]; dv = RD.ready("dev"); J += [(None, 0, 1, k[:3]) for k in dv]; today = []
for part in (0, 1):
    q = [j for j in J[part::2] if j[0] is None or there(*j[:3])]; v = json.loads((O / f"kindpart_{part}.json").read_text()); assert len(q) == len(v) and all(str(a[2]) == b[0] for a, b in zip(q, v)), "order"; today += [(a[3], a[2], b[1]) for a, b in zip(q, v)]
who = [(r["who"], r["kind"]) for p in sorted(O.glob("voice_?.pkl")) for r in pickle.loads(p.read_bytes()) if r["use"] == "test"] + [(k[:3], 1) for k in dv]; T = [json.loads((O / f"test_plain_{s}.json").read_text())["kind"] for s in "123"]; assert all(len(t) == len(who) and all(str(a[1]) == b[0] for a, b in zip(who, t)) for t in T); new = [(w, k, float(np.mean([t[i][1] for t in T]))) for i, (w, k) in enumerate(who)]
ps = sorted({w for w, *_ in new}); rng = np.random.default_rng(0)
def score(Q, W_): return np.mean([sum(W_[w] * v for w, k, v in Q if k == c) / max(1e-9, sum(W_[w] for w, k, v in Q if k == c)) for c in (0, 1, 2)])
one = {p: 1 for p in ps}; d = []
for _ in range(2000):
    c = rng.choice(len(ps), len(ps)); w = {p: int((c == i).sum()) for i, p in enumerate(ps)}
    if all(any(w[a] for a, k, _ in new if k == q) for q in (0, 1, 2)): d.append(100 * (score(new, w) - score(today, w)))
print(len(ps), "people; kind of voice: today", round(100 * score(today, one), 2), "shared", round(100 * score(new, one), 2), "difference interval", np.percentile(d, [2.5, 97.5]).round(2)); [print("  kind", c, "today", round(100 * np.mean([v for _, k, v in today if k == c]), 1), "shared", round(100 * np.mean([v for _, k, v in new if k == c]), 1)) for c in (0, 1, 2)]
A_, B_ = (np.mean([[v for _, v in json.loads((O / f"test_{n}_{s}.json").read_text())["hum_key"]] for s in "123"], 0) for n in ("plain", "separate")); D1 = 100 * (A_ - B_); so = np.array([a for a, _ in json.loads((O / "test_plain_1.json").read_text())["hum_key"]]); u = np.unique(so); ix = rng.integers(0, len(u), (20000, len(u))); print("key of hums: hums changed for the better", int((D1 > 0).sum()), "worse", int((D1 < 0).sum()), "interval", np.percentile(np.array([D1[so == x].sum() for x in u])[ix].sum(1) / np.array([(so == x).sum() for x in u])[ix].sum(1), [2.5, 97.5]).round(3))
