"""Development only: which notes give the best key guess, and how strongly should they count?

Data: HumTrans F01-F05 and M01 (reference = whole written tune) and Vocadito training-role singers (reference = whole annotated song).
Reference key: Krumhansl-Kessler correlation on the human or written notes of the WHOLE item, a different method and more notes than the
guess sees. No key labels exist. Held-out singers are not read here.
"""
import csv, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "source"), str(W / "bpdr_sts/src"), str(W / "bpdr_sts/tools"), str(W)]
from bpdr_input.studio import musical_context as M
KK = {"major": [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], "minor": [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]}
def ref_key(h):
    """(class, margin): margin is the correlation gap to the best key of a different class."""
    s = [(np.corrcoef(h, np.roll(KK[m], k))[0, 1], M.relative_major(k, m)) for m in KK for k in range(12)]; b = max(s); return b[1], float(b[0] - max(x[0] for x in s if x[1] != b[1]))
def vocadito_ref(track):
    h = np.zeros(12)
    for r in csv.reader(open(W / f"datasets/vocadito/Annotations/Notes/{track}_notesA1.csv")):
        h[int(round(69 + 12 * np.log2(float(r[1]) / 440))) % 12] += float(r[2])
    return h
def notes_of(x):
    """The three candidate note sources for one window of audio."""
    from bpdr_input.studio import boundary, evidence as E
    d = len(x) / E.SR; trk = E.pesto_track(E.normalize(x)); hints = boundary.extract_boundary_hints(trk, x=E.normalize(x), sr=E.SR)
    from bpdr_input.studio.pipeline import _tuning_center_cents
    c = _tuning_center_cents(trk) or 0.0; fix = dict(trk, f0=trk["f0"] * 2 ** (-c / 1200))              # same take, moved onto the piano grid
    return {"pesto": E.notes_from_track(trk, d), "boundary": boundary.notes_from_track_with_boundary_hints(trk, hints, end_s=d, sr=E.SR),
            "pesto_tuned": E.notes_from_track(fix, d), "boundary_tuned": boundary.notes_from_track_with_boundary_hints(fix, hints, end_s=d, sr=E.SR)}
def windows(track, sec=20.0):
    from bpdr_input.studio import evidence as E
    x, _ = E.load_mono(W / f"datasets/vocadito/Audio/{track}.wav", sr=E.SR, max_s=None); n = int(sec * E.SR)
    return [(i, x[i * n:(i + 1) * n]) for i in range(max(1, len(x) // n)) if len(x[i * n:(i + 1) * n]) > 8 * E.SR]
def job(a):
    import torch; torch.set_num_threads(1); kind, k = a; out = []
    if kind == "v":
        h = vocadito_ref(k); rk, mg = ref_key(h); both = M.key_posterior(h, 1.0)["best_class"] == rk
        for i, x in windows(k): out.append((k, rk, mg, {m: M.pitch_class_seconds(n).tolist() for m, n in notes_of(x).items()}, bool(both)))
    else:
        from bpdr_input.studio import evidence as E
        z = np.load(W / f"datasets/humtrans_r1/analysis/{k}.ref.npz"); nid, r = z["nid"], z["ref"]; h = np.zeros(12); cnt = 0
        for i in np.unique(nid[nid >= 0]):
            w = nid == i
            if w.sum() >= 4: h[(int(round(np.median(r[w]) / 100)) + 9) % 12] += w.sum() * .02; cnt += 1
        if cnt < 8: return out
        x, _ = E.load_mono(W / f"datasets/humtrans_r1/audio/{k}.wav", max_s=20.0); rk, mg = ref_key(h); both = M.key_posterior(h, 1.0)["best_class"] == rk
        out.append((k, rk, mg, {m: M.pitch_class_seconds(n).tolist() for m, n in notes_of(x).items()}, bool(both)))
    return out
if __name__ == "__main__":
    from tools.benchmark_studio_vocadito import load_vocadito_windows
    meta = {r["track_id"]: r["singer_id"] for r in csv.DictReader(open(W / "datasets/vocadito/vocadito_metadata.csv"))}
    tr = sorted({w["person"] for w in load_vocadito_windows()}); vt = [f"vocadito_{t}" for t, s in meta.items() if s in tr]
    hum = [k for k in sorted(os.path.basename(p)[:-8] for p in glob.glob(str(W / "datasets/humtrans_r1/analysis/*.ref.npz"))) if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01")][::4]
    cache = W / "results/studio/context/key_dev_features.json"
    if cache.is_file(): R = json.loads(cache.read_text())
    else:
      with ProcessPoolExecutor(4) as ex: R = [r for q in ex.map(job, [("v", k) for k in vt] + [("h", k) for k in hum], chunksize=2) for r in q]
    cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(R)); allR = R
    clear = np.array([r[4] and r[2] >= .05 for r in R])                          # both key methods agree on the full notes, and by a margin
    print("two methods agree on the full human notes:", round(float(np.mean([r[4] for r in R])), 3), "| clear reference:", round(float(clear.mean()), 3))
    R = [r for r, c in zip(R, clear) if c] if "clear" in sys.argv else R
    who = [meta[r[0].split("_")[1]] if r[0].startswith("voc") else r[0][:3] for r in R]; res = {}
    for m in R[0][3]:
        for w in (.25, .5, 1., 1.5, 2., 3., 4., 6.):
            P = [M.key_posterior(r[3][m], w) for r in R]; ok = np.array([p["best_class"] == r[1] for p, r in zip(P, R)]); c = np.array([p["confidence"] for p in P]); top2 = np.array([r[1] in (p["best_class"], p["second_class"]) for p, r in zip(P, R)])
            nll = -np.log(np.maximum([p["probabilities"][r[1]] for p, r in zip(P, R)], 1e-3)); by = lambda v: float(np.mean([np.mean([a for a, b in zip(v, who) if b == s]) for s in sorted(set(who))])); sure = c >= M.ASK_BELOW
            res[f"{m}|{w}"] = dict(right=round(by(ok), 3), in_top2=round(by(top2), 3), nll=round(by(nll), 3), sure_share=round(float(sure.mean()), 3), right_when_sure=round(float(ok[sure].mean()), 3) if sure.any() else None, right_when_unsure=round(float(ok[~sure].mean()), 3) if (~sure).any() else None)
    best = min(res, key=lambda k: res[k]["nll"]); out = dict(schema="key_confidence_dev/0.1", windows=len(R), singers=len(set(who)), vocadito_training_singers=tr, unclear_reference_share=round(float(np.mean([r[2] < .05 for r in R])), 3), results=res, best_by_nll=best)
    p = W / "results/studio/context"; p.mkdir(parents=True, exist_ok=True); (p / ("key_confidence_dev_clear.json" if "clear" in sys.argv else "key_confidence_dev.json")).write_text(json.dumps(out, indent=1), "utf-8")
    print({k: v for k, v in out.items() if k != "results"}); [print(k, v) for k, v in res.items()]
