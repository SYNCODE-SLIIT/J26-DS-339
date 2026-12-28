"""Checks of automatic labels against human Hooktheory annotations."""
import collections

import numpy as np

from .sources import norm


def matched_pairs(new, hook):
    by = collections.defaultdict(list)
    for h in hook:
        by[(norm(h["artist"]), norm(h["title"]))].append(h)
    return [(s, h) for s in new for h in by.get((norm(s["artist"]), norm(s["title"])), [])]


def best_alignment(s, h):
    """Best placement of a human section inside a song, over offsets and half/double tempo."""
    a, best = s["chord_abs"], dict(root=0.0, exact=0.0, ratio=1, offset=0)
    for ratio in (1, 2, 0.5):
        hc = h["chord_abs"]
        hc = np.repeat(hc, 2) if ratio == 2 else hc[::2] if ratio == 0.5 else hc
        n, m = len(hc), max((hc >= 0).sum(), 1)
        if n > len(a) or n < 8:
            continue
        W = np.lib.stride_tricks.sliding_window_view(a, n)
        ok = (W >= 0) & (hc >= 0)
        root = ((W // 7 == hc // 7) & ok).sum(1) / m
        i = int(root.argmax())
        if root[i] > best["root"]:
            best = dict(root=float(root[i]), exact=float(((W[i] == hc) & ok[i]).sum() / m), ratio=ratio, offset=i)
    return best


def chord_check(new, hook, seed=0):
    pairs = matched_pairs(new, hook)
    rng = np.random.default_rng(seed)
    real = [dict(best_alignment(s, h), id=s["id"], title=s["title"]) for s, h in pairs]
    control = [best_alignment(new[rng.integers(len(new))], h) for _, h in pairs]
    return real, control


def key_accuracy(km, songs, **kw):
    d = [int((km.estimate(h, modulate=False, **kw)[0][0] - h["key"][0]) % 12) for h in songs]
    return np.mean(np.array(d) == 0), collections.Counter(d).most_common(4)
