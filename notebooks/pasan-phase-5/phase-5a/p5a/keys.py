"""Relative-major key model fitted on human-labelled keys, with Viterbi smoothing so songs may modulate."""
import numpy as np


class KeyModel:
    def __init__(self, songs, w_mel=1.0, w_chord=1.0, change_cost=12.0):
        u, m, bi = np.ones(84), np.ones(12), np.full((84, 84), 0.05)
        for s in songs:
            k = s["key"][0]
            c = s["chord_abs"]
            c = np.where(c >= 0, ((c // 7 - k) % 12) * 7 + c % 7, -1)
            np.add.at(u, c[c >= 0], 1)
            ch = np.flatnonzero((c[1:] != c[:-1]) & (c[1:] >= 0) & (c[:-1] >= 0))
            np.add.at(bi, (c[ch], c[ch + 1]), 1)
            n = s["notes"]
            np.add.at(m, ((n[:, 2] - k) % 12).astype(int), np.clip(n[:, 1] - n[:, 0], 0, 4))
        self.lu, self.lm = np.log(u / u.sum()), np.log(m / m.sum())
        self.lb = np.log(bi / bi.sum(1, keepdims=True))
        self.w_mel, self.w_chord, self.change_cost = w_mel, w_chord, change_cost

    def bar_scores(self, song, use_chords=True, use_melody=True, vocal_only=True):
        bars = song["bar"] - song["bar"].min()
        B, T = bars.max() + 1, len(bars)
        S = np.zeros((B, 12))
        if use_chords:
            c = song["chord_abs"]
            for k in range(12):
                r = np.where(c >= 0, ((c // 7 - k) % 12) * 7 + c % 7, -1)
                ok = r >= 0
                np.add.at(S[:, k], bars[ok], 0.25 * self.w_chord * self.lu[r[ok]])
                j = np.flatnonzero((r[1:] != r[:-1]) & ok[1:] & ok[:-1])
                np.add.at(S[:, k], bars[j + 1], 0.5 * self.w_chord * self.lb[r[j], r[j + 1]])
        if use_melody:
            n = song["notes"][song["src"] == 0] if vocal_only else song["notes"]
            b = np.floor(n[:, 0]).astype(int)
            ok = (b >= 0) & (b < T)
            n, b = n[ok], b[ok]
            d = 0.5 * self.w_mel * np.clip(n[:, 1] - n[:, 0], 0, 4)
            for k in range(12):
                np.add.at(S[:, k], bars[b], d * self.lm[((n[:, 2] - k) % 12).astype(int)])
        return S, bars

    def estimate(self, song, modulate=True, **kw):
        """Returns key per beat and the per-beat log-score margin between the best and second-best global key."""
        S, bars = self.bar_scores(song, **kw)
        tot = np.sort(S.sum(0))
        margin = (tot[-1] - tot[-2]) / max(len(S), 1)
        if not modulate:
            return np.full(len(bars), S.sum(0).argmax()), margin
        V, P = S[0].copy(), np.zeros((len(S), 12), int)
        for t in range(1, len(S)):
            best = V.argmax()
            jump = V[best] - self.change_cost
            P[t] = np.where(V >= jump, np.arange(12), best)
            V = np.maximum(V, jump) + S[t]
        path = [V.argmax()]
        for t in range(len(S) - 1, 0, -1):
            path.append(P[t][path[-1]])
        return np.array(path[::-1])[bars], margin
