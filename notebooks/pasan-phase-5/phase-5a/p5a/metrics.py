import numpy as np

from .harmony import CHORD_TONES, FUNCTION

OVERLAP = (CHORD_TONES @ CHORD_TONES.T) / np.maximum(
    CHORD_TONES.sum(1)[:, None] + CHORD_TONES.sum(1)[None] - CHORD_TONES @ CHORD_TONES.T, 1)


def song_stats(pred, y, mask, logp=None, rng=None):
    """Additive counts for one song, so songs can be bootstrapped."""
    m = mask
    p, t = pred[m], y[m]
    pair = m[1:] & m[:-1]
    tc, pc = (y[1:] != y[:-1])[pair], (pred[1:] != pred[:-1])[pair]
    near = np.zeros(len(y), bool)
    c = np.flatnonzero((y[1:] != y[:-1]) & pair)
    for d in (-1, 0, 1):
        near[np.clip(c + d, 0, len(y) - 1)] = True
    near = near[:-1][pair]
    ft, fp = FUNCTION[t], FUNCTION[p]
    f = ft >= 0
    conf = np.zeros((84, 84))
    np.add.at(conf, (t, p), 1)
    nll = -logp[m, t].sum() if logp is not None else np.nan
    # exact change F1 expected from placing the same number of changes at random
    s = dict(n=m.sum(), hit=(p == t).sum(), root=(p // 7 == t // 7).sum(), overlap=OVERLAP[p, t].sum(),
             fn=f.sum(), fhit=(ft == fp)[f].sum(), pairs=len(tc), tc=tc.sum(), pc=pc.sum(), tp=(tc & pc).sum(),
             near=(near & pc).sum(), nll=nll, uniq=len(np.unique(p)), uniq_t=len(np.unique(t)), songs=1)
    return s, conf


def summarize(stats, confs=None):
    g = {k: float(sum(s[k] for s in stats)) for k in stats[0]}
    r = dict(acc=g["hit"] / g["n"], root=g["root"] / g["n"], func=g["fhit"] / max(g["fn"], 1),
             overlap=g["overlap"] / g["n"], nll=g["nll"] / g["n"],
             change_f1=2 * g["tp"] / max(g["tc"] + g["pc"], 1),
             change_f1_random=2 * g["tc"] * g["pc"] / max(g["pairs"], 1) / max(g["tc"] + g["pc"], 1),
             change_rate=g["pc"] / max(g["pairs"], 1), true_rate=g["tc"] / max(g["pairs"], 1),
             near_prec=g["near"] / max(g["pc"], 1), uniq=g["uniq"] / g["songs"], uniq_true=g["uniq_t"] / g["songs"])
    if confs is not None:
        C = sum(confs)
        sup = C.sum(1) > 0
        f1 = 2 * np.diag(C) / np.maximum(C.sum(0) + C.sum(1), 1)
        r["macro_f1"] = float(f1[sup].mean())
    r["n_beats"], r["n_songs"] = int(g["n"]), int(g["songs"])
    return r


def bootstrap(a, b=None, key=("hit", "n"), B=2000, seed=0):
    """95% interval of a song-resampled ratio, or of the paired difference a-b."""
    rng = np.random.default_rng(seed)
    A = np.array([[s[k] for k in key] for s in a], float)
    I = rng.integers(len(A), size=(B, len(A)))
    v = A[I].sum(1)
    v = v[:, 0] / v[:, 1]
    if b is not None:
        D = np.array([[s[k] for k in key] for s in b], float)[I].sum(1)
        v = v - D[:, 0] / D[:, 1]
    return np.percentile(v, [2.5, 97.5])
