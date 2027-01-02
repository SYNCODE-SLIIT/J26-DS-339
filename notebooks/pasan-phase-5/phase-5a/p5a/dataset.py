"""Song streams -> tensors. A window is a run of beats starting on a downbeat; evaluation beats are fixed per song."""
import hashlib

import numpy as np
import torch

from .harmony import CHORD_TONES
from .sources import norm

SLOTS = 4
F_DIM = SLOTS * 15 + 14
MAX_NOTES = 224
BAD_MEDIUM = {"low_vocal_or_instrumental", "likely_rap_or_speech", "rough_or_fragmented_vocals", "high_no_chord",
              "very_high_no_chord", "silent_accompaniment", "low_meter_consistency", "low_beat_confidence"}


def split_of(artist):
    x = int(hashlib.sha1(norm(artist).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if x < 0.70 else "val" if x < 0.85 else "test"


def featurize(song, key, fill=False):
    """Beat-aligned melody features in the frame of `key` (array per beat). Uses no chord information."""
    T = len(key)
    n = song["notes"] if fill else song["notes"][song["src"] == 0]
    src = song["src"] if fill else song["src"][song["src"] == 0]
    X = np.zeros((T, F_DIM), np.float32)
    cov = np.zeros(T, np.float32)
    n_ok = (n[:, 1] > 0) & (n[:, 0] < T)
    n, src = n[n_ok], src[n_ok]
    if len(n) == 0:
        return X, cov, np.zeros((0, 4), np.float32), np.zeros(T, np.float32)
    med = np.median(n[:, 2])
    pcp = np.zeros((T, 12), np.float32)
    fit = np.zeros(T, np.float32)
    rel = []
    for (s, e, m), f in zip(n, src):
        b0 = min(max(int(np.floor(s)), 0), T - 1)
        rel.append((s, e, (m - key[b0]) % 12, (m - med) / 12))
        for b in range(max(0, int(np.floor(s))), min(T, int(np.ceil(e)))):
            pc, w = int(m - key[b]) % 12, min(e, b + 1) - max(s, b)
            pcp[b, pc] += w
            cov[b] += w
            X[b, -1] = max(X[b, -1], f)
            c = song["chord_abs"][b]
            if c >= 0 and CHORD_TONES[c, int(m) % 12]:
                fit[b] += w
        a, z = int(np.round(s * SLOTS)), int(np.round(e * SLOTS))
        for q in range(max(a, 0), min(max(z, a + 1), T * SLOTS)):
            b, k = divmod(q, SLOTS)
            o = k * 15
            X[b, o:o + 12] = 0
            X[b, o + int(m - key[b]) % 12] = 1
            X[b, o + 12] = (m - med) / 12
            X[b, o + 13] = 1
            X[b, o + 14] = q == a
    X[:, SLOTS * 15:SLOTS * 15 + 12] = pcp
    X[:, -2] = np.clip(cov, 0, 1)
    return X, np.clip(cov, 0, 1), np.array(rel, np.float32), fit


def prepare(song, key, fill=False):
    X, cov, rel, fit = featurize(song, key, fill)
    c = song["chord_abs"]
    y = np.where(c >= 0, ((c // 7 - key) % 12) * 7 + c % 7, -100)
    g = np.zeros(14, np.float32)
    g[song["genres"]] = 1
    return dict(id=song["id"], artist=song["artist"], title=song.get("title", ""), X=X, y=y, cov=cov, fit=fit, rel=rel, genre=g,
                pos=np.clip(song["pos"], 0, 7), meter=song["meter"], tags=set(song["tags"]),
                primary=song.get("primary_genre"), onbeat=song.get("stats", {}).get("onbeat", 1.0), margin=song.get("margin", 1.0))


def window_ok(p, a, L, level):
    """Quality rule for beats a:a+L of a prepared song."""
    y, cov = p["y"][a:a + L], p["cov"][a:a + L]
    if len(y) < 16:
        return False
    lab = y >= 0
    if cov.sum() < 0.15 * len(y) or lab.mean() < 0.5:
        return False
    if level == "loose":
        return True
    if p["tags"] & BAD_MEDIUM or cov.mean() < 0.35 or lab.mean() < 0.85 or p["margin"] < 0.1 or p["onbeat"] < 0.6:
        return False
    if len(np.unique(y[lab])) < 2:
        return False
    if level == "medium":
        return True
    return p["fit"][a:a + L].sum() / max(cov.sum(), 1e-6) >= 0.60 and p["onbeat"] >= 0.8


class Corpus:
    """All songs of one split, concatenated; windows are (start, song_end) pairs gathered on the device."""

    def __init__(self, songs, L=64, hop=16, level="medium", device="mps", train=True):
        self.L, self.songs = L, songs
        cat = lambda k: np.concatenate([p[k] for p in songs])
        self.off = np.r_[0, np.cumsum([len(p["y"]) for p in songs])]
        t = lambda a, d=torch.long: torch.as_tensor(a, dtype=d, device=device)
        self.X, self.y = t(cat("X"), torch.float32), t(cat("y"))
        self.pos, self.meter = t(cat("pos")), t(cat("meter"))
        self.genre = t(np.stack([p["genre"] for p in songs]), torch.float32)
        st, sid = [], []
        for i, p in enumerate(songs):
            db = np.flatnonzero(p["pos"] == 0)
            T, last = len(p["y"]), -10 ** 9
            for a in db:
                if a - last < hop or (a + min(L, 16) > T):
                    continue
                if train and not window_ok(p, a, L, level):
                    continue
                st.append(self.off[i] + a), sid.append(i)
                last = a
        self.start, self.sid = t(st), t(sid)
        self.end = t(self.off[1:])
        self.rel = None

    def __len__(self):
        return len(self.start)

    def note_table(self, device):
        """Per-window note lists for the note-token model."""
        N = np.zeros((len(self), MAX_NOTES, 4), np.float32)
        M = np.zeros((len(self), MAX_NOTES), bool)
        for j, (s, i) in enumerate(zip(self.start.cpu().numpy(), self.sid.cpu().numpy())):
            a, r = s - self.off[i], self.songs[i]["rel"]
            r = r[(r[:, 0] >= a) & (r[:, 0] < a + self.L)][:MAX_NOTES] if len(r) else r
            if len(r):
                N[j, :len(r)] = r - np.array([a, a, 0, 0], np.float32)
                M[j, :len(r)] = True
        self.rel = (torch.as_tensor(N, device=device), torch.as_tensor(M, device=device))

    def batch(self, idx):
        s, i = self.start[idx], self.sid[idx]
        q = s[:, None] + torch.arange(self.L, device=s.device)
        ok = q < self.end[i][:, None]
        q = torch.where(ok, q, s[:, None])
        b = dict(X=self.X[q] * ok[..., None], y=torch.where(ok, self.y[q], -100), pos=self.pos[q], meter=self.meter[q],
                 ok=ok, genre=self.genre[i])
        if self.rel is not None:
            b["notes"], b["note_ok"] = self.rel[0][idx], self.rel[1][idx]
        if getattr(self, "tempo", None) is not None:
            b["tempo"] = self.tempo[i]
        return b


def eval_mask(p, L=64, level="medium"):
    """Fixed beats that count for scoring: labelled beats inside non-overlapping qualifying 64-beat windows."""
    m = np.zeros(len(p["y"]), bool)
    a = next(iter(np.flatnonzero(p["pos"] == 0)), 0)
    while a + 16 <= len(m):
        if window_ok(p, a, L, level):
            m[a:a + L] = True
        a += L
    return m & (p["y"] >= 0)
