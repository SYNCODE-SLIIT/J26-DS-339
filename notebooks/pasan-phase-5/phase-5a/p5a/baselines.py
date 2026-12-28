"""Non-neural reference points. All are fitted on training songs only."""
import numpy as np

from .harmony import CHORD_TONES


def _seqs(train):
    for p in train:
        m = p["eval"]
        yield p["y"], m, p["pos"], p["X"][:, 60:72]


class Majority:
    def fit(self, train):
        c = np.ones(84)
        for y, m, _, _ in _seqs(train):
            np.add.at(c, y[m], 1)
        self.lp = np.log(c / c.sum())
        return self

    def predict(self, p):
        T = len(p["y"])
        return np.full(T, self.lp.argmax()), np.tile(self.lp, (T, 1))


class HMM:
    """Chord bigram (stay probability by beat position) with a multinomial melody emission."""

    def __init__(self, weight=1.0, use_melody=True):
        self.w, self.use = weight, use_melody

    def fit(self, train):
        E, A = np.full((84, 12), 0.5) + 2 * CHORD_TONES, np.full((84, 84), 0.02)
        stay, tot, pi = np.ones(8), np.full(8, 2.0), np.ones(84)
        for y, m, pos, pcp in _seqs(train):
            np.add.at(E, y[m], pcp[m])
            np.add.at(pi, y[m], 1)
            j = np.flatnonzero(m[1:] & m[:-1])
            same = y[j] == y[j + 1]
            np.add.at(tot, pos[j + 1], 1)
            np.add.at(stay, pos[j + 1], same)
            np.add.at(A, (y[j][~same], y[j + 1][~same]), 1)
        np.fill_diagonal(A, 0)
        self.E, self.pi = np.log(E / E.sum(1, keepdims=True)), np.log(pi / pi.sum())
        self.A, self.stay = A / A.sum(1, keepdims=True), stay / tot
        return self

    def predict(self, p):
        T = len(p["y"])
        em = self.w * p["X"][:, 60:72] @ self.E.T if self.use else np.zeros((T, 84))
        M = [np.log(np.eye(84) * s + (1 - s) * self.A + 1e-12) for s in self.stay]
        lse = lambda a, ax: np.logaddexp.reduce(a, axis=ax)
        f, v, bk = np.zeros((T, 84)), self.pi + em[0], np.zeros((T, 84), int)
        f[0] = v
        for t in range(1, T):
            m = M[p["pos"][t]]
            f[t] = lse(f[t - 1][:, None] + m, 0) + em[t]
            s = v[:, None] + m
            bk[t] = s.argmax(0)
            v = s.max(0) + em[t]
        b = np.zeros((T, 84))
        for t in range(T - 2, -1, -1):
            b[t] = lse(M[p["pos"][t + 1]] + (em[t + 1] + b[t + 1])[None], 1)
        g = f + b
        g -= lse(g, 1)[:, None]
        path = [int(v.argmax())]
        for t in range(T - 1, 0, -1):
            path.append(int(bk[t][path[-1]]))
        self.viterbi = np.array(path[::-1])
        return g.argmax(1), g
