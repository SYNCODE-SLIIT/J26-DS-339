"""Recurring runs on the growing dataset. See AUTORUN.md.

python -m p5a.auto split            once: choose the fixed validation and test songs
python -m p5a.auto build R01        snapshot all finished songs and prepare them
python -m p5a.auto train R01 NAME SEED
python -m p5a.auto test R01 NAME... score saved models on validation and the fixed test songs
"""
import fcntl
import hashlib
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .config import CKPT, DATA, ROOT, RUNS, TRACKS
from .dataset import Corpus, eval_mask, prepare, split_of, window_ok
from .halfbar import HalfBar, add_tempo
from .harmony import CHORD_TONES, FUNCTION
from .keys import KeyModel
from .models import BeatTransformer
from .sources import load_hooktheory, load_old, norm, read_track
from .train import DEV, fit, predict, score

AUTO, STORE, SPLIT = DATA / "auto", DATA / "auto/store", ROOT / "auto_split.json"
N_TEST = 340
FIRST = ROOT / "snapshot_ids.json"  # the 1,281 songs used before the autoruns


# ---------------------------------------------------------------- songs and splits
def _read(i):
    return i, read_track(TRACKS / i)


def songs(run=None):
    """All finished songs. Already parsed ones come from a cache; a run's id list is frozen in auto/<run>/."""
    AUTO.mkdir(parents=True, exist_ok=True)
    f = AUTO / "songs.pkl"
    have = pickle.loads(f.read_bytes()) if f.exists() else {}
    todo = [p.name for p in TRACKS.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name not in have]
    with ProcessPoolExecutor(5) as ex:
        got = {i: s for i, s in ex.map(_read, todo, chunksize=16) if s}
    if got:
        have.update(got)
        f.write_bytes(pickle.dumps(have))
    print(f"{len(have)} songs ({len(got)} newly read, {len(todo) - len(got)} unreadable)")
    return [have[i] for i in sorted(have)]


def make_split():
    """Test: artists with no song in the first snapshot, so no earlier model or decision has touched them.
    Validation: the earlier validation artists plus new ones from the same hash range. Both are frozen song lists."""
    if SPLIT.exists():
        raise SystemExit("auto_split.json exists; the split is fixed")
    S = songs()
    first = set(json.loads(FIRST.read_text()))
    old_artists = {norm(s["artist"]) for s in S if s["id"] in first}
    old_titles = {norm(s["title"]) for s in S if s["id"] in first}
    h = lambda s: hashlib.sha1(("autorun-test:" + norm(s["artist"])).encode()).hexdigest()
    fresh = sorted((s for s in S if norm(s["artist"]) and norm(s["title"]) and norm(s["artist"]) not in old_artists
                    and norm(s["title"]) not in old_titles), key=lambda s: (h(s), s["id"]))
    test = fresh[:N_TEST]
    ta = {norm(s["artist"]) for s in test}
    val = [s for s in S if split_of(s["artist"]) == "val" and norm(s["artist"]) not in ta]
    SPLIT.write_text(json.dumps(dict(test=[s["id"] for s in test], val=[s["id"] for s in val],
                                     made_from=len(S)), indent=0))
    print(len(test), "test,", len(val), "validation")


# ---------------------------------------------------------------- preparation
def _prep(j):
    return prepare(*j)


def build(run):
    S = songs()
    split = json.loads(SPLIT.read_text())
    first = set(json.loads(FIRST.read_text()))
    te, va = set(split["test"]), set(split["val"])
    held = [s for s in S if s["id"] in te | va]
    ha, ht = {norm(s["artist"]) for s in held}, {norm(s["title"]) for s in held}
    clean = lambda s: norm(s["artist"]) not in ha and norm(s["title"]) not in ht
    train = [s for s in S if clean(s)]
    hook = [h for h in load_hooktheory() if clean(h)]
    old = load_old()
    km = KeyModel(hook)
    for s in S:
        s["_key"], s["margin"] = km.estimate(s)
    mel = lambda s: km.estimate(s, modulate=False, use_chords=False)[0]
    jobs = [("new", (s, s["_key"])) for s in train]
    jobs += [("hook", (h, h["key"])) for h in hook if h["split"] != "VALID"]
    jobs += [("old", (o, o["key"])) for o in old if o["split"] == "train"]
    ev = {n: [s for s in held if s["id"] in ids] for n, ids in (("val", va), ("test", te))}
    out = AUTO / run
    out.mkdir(parents=True, exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        P = list(ex.map(_prep, (j for _, j in jobs), chunksize=64))
        E = {}
        for n, L in ev.items():
            E[n] = list(ex.map(_prep, ((s, s["_key"]) for s in L), chunksize=16))
            E[n + "_melkey"] = list(ex.map(_prep, ((s, mel(s)) for s in L), chunksize=16))
            for a, b in zip(E[n], E[n + "_melkey"]):
                a["eval"] = b["eval"] = eval_mask(a)
            for k in (n, n + "_melkey"):
                E[k] = [p for p in E[k] if p["eval"].any()]
    (STORE / "eval.pkl").write_bytes(pickle.dumps(E))
    # Labels and scored beats must stay identical between runs, or results are not comparable.
    ref = {k: {p["id"]: hashlib.sha1(p["y"].tobytes() + p["eval"].tobytes()).hexdigest() for p in v} for k, v in E.items()}
    f = ROOT / "auto_eval_hash.json"
    if f.exists() and json.loads(f.read_text()) != ref:
        raise SystemExit("Validation/test labels changed; restore the labels used in auto_eval_hash.json before training")
    f.write_text(json.dumps(ref, indent=0))
    off = np.r_[0, np.cumsum([len(p["y"]) for p in P])]
    for k, d in (("X", np.float32), ("y", np.int64), ("pos", np.int64), ("meter", np.int64)):
        np.save(STORE / f"{k}.npy", np.concatenate([p[k] for p in P]).astype(d))
    W = {}
    for lv in ("loose", "medium"):
        w = []
        for i, p in enumerate(P):
            last, T = -10 ** 9, len(p["y"])
            for a in np.flatnonzero(p["pos"] == 0):
                if a - last >= 16 and a + 16 <= T and window_ok(p, a, 64, lv):
                    w.append((off[i] + a, i))
                    last = a
        W[lv] = np.array(w)
    np.savez(STORE / "index.npz", off=off, genre=np.stack([p["genre"] for p in P]),
             source=np.array([["new", "hook", "old"].index(k) for k, _ in jobs]),
             first=np.array([p["id"] in first and split_of(p["artist"]) == "train" for p in P]), **W)
    (out / "snapshot_ids.json").write_text(json.dumps([s["id"] for s in S], indent=0))
    src = np.array([k for k, _ in jobs])
    info = dict(run=run, songs=len(S), train_songs=len(train),
                first_train_songs=int(sum(s["id"] in first and split_of(s["artist"]) == "train" for s in train)),
                eval_songs={k: len(v) for k, v in E.items()},
                eval_beats={k: int(sum(p["eval"].sum() for p in v)) for k, v in E.items()},
                windows={f"{lv}/{k}": int((src[W[lv][:, 1]] == k).sum()) for lv in W for k in ("new", "hook", "old")})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- chord timing in the training labels
def odd_beats(y, pos, meter):
    """Beats whose chord is probably misplaced, in 4/4 bars only: beat 1 when the chord changes on beat 2 instead,
    beat 4 when the chord changes there, and any chord that lasts a single beat."""
    T = len(y)
    ch = np.r_[True, y[1:] != y[:-1], True]            # ch[t]: a new chord starts at t
    odd = ch[:-1] & ch[1:]                             # lasts one beat
    late = np.zeros(T, bool)
    late[:-1] = (pos[:-1] == 0) & (pos[1:] == 1) & ch[1:T] & ~ch[:T - 1] & ~odd[1:]  # not when beat 2 is itself a blip
    odd |= late | ((pos == 3) & ch[:-1])
    return odd & (meter == 4) & (y >= 0)


def fill_bars(y, pos, meter):
    """Pasan's rule: in 4/4, a chord that lasts three or more beats of a bar takes the whole bar."""
    y = y.copy()
    for a in np.flatnonzero((pos == 0) & (meter == 4)):
        w = y[a:a + 4]
        if len(w) < 4 or (w < 0).any() or (pos[a:a + 4] != np.arange(4)).any():
            continue
        u, n = np.unique(w, return_counts=True)
        if n.max() == 3:
            y[a:a + 4] = u[n.argmax()]
    return y


def timing():
    """Writes the training-only variants next to the labels. Hooktheory is annotated by people, so it stays as it is.
    Validation and test labels are never touched."""
    z = np.load(STORE / "index.npz")
    y, pos, met = (np.load(STORE / f"{k}.npy") for k in ("y", "pos", "meter"))
    w, yb, stat = np.ones(len(y), np.float32), y.copy(), {}
    for i, k in enumerate(z["source"]):
        q = slice(z["off"][i], z["off"][i + 1])
        odd, new = odd_beats(y[q], pos[q], met[q]), fill_bars(y[q], pos[q], met[q])
        t = stat.setdefault(["new", "hook", "old"][k], np.zeros(3))
        t += [(y[q] >= 0).sum(), odd.sum(), (new != y[q]).sum()]
        if k != 1:
            w[q][odd] = 0.3
            yb[q] = new
    np.save(STORE / "w_timing.npy", w)
    np.save(STORE / "y_bar.npy", yb)
    print({k: dict(odd=f"{t[1] / t[0]:.1%}", changed_by_bar_rule=f"{t[2] / t[0]:.1%}") for k, t in stat.items()})


# ---------------------------------------------------------------- chord variety
def varied(y, off, src):
    """Pasan's older rule, per song: at least 4 different chords, and no chord on more than half of the labelled beats.
    Only the new songs are judged: Hooktheory entries are short sections, and old Jamendo already passed a variety rule."""
    ok = np.ones(len(src), bool)
    for i in np.flatnonzero(src == 0):
        v = np.asarray(y[off[i]:off[i + 1]])
        n = np.bincount(v[v >= 0], minlength=84)
        ok[i] = (n > 0).sum() >= 4 and n.max() <= 0.5 * n.sum()
    return ok


# ---------------------------------------------------------------- training data shared between processes
class Store:
    """Memory-mapped training windows, so parallel runs share one copy of the arrays."""

    def __init__(self, sources, level, only_first=False, new_share=0, L=64, labels="y", weights=None, variety=False, mel_key=0.0, cw=0.0, melody=None, pick=0):
        z = np.load(STORE / "index.npz")
        t = lambda k: torch.from_numpy(np.load(STORE / f"{k}.npy", mmap_mode="c"))
        self.X, self.y, self.pos, self.meter, self.L, self.rel = t("X"), t(labels), t("pos"), t("meter"), L, None
        self.w = t(weights) if weights else None
        self.mel_key = mel_key  # share of windows shown in the frame of the melody-only key
        self.shift = t("key_shift") if mel_key else None
        self.genre, self.end = torch.from_numpy(z["genre"]), torch.from_numpy(z["off"][1:])
        w, src = z[level], z["source"]
        self.cw = None
        if cw:
            n = torch.bincount(self.y[self.y >= 0], minlength=84).float()
            c = (n.sum() / n.clamp(min=50)) ** cw
            self.cw = c / (c * n).sum() * n.sum()
        if variety:
            w = w[varied(np.load(STORE / "y.npy", mmap_mode="r"), z["off"], src)[w[:, 1]]]
        if melody:  # R13: leaves out the new songs with the worst melodies, or as many random ones
            from .r13 import kept
            i = src[w[:, 1]] == 0
            m = np.unique(z["medium"][:, 1])
            ok = np.ones(len(w), bool)
            ok[i] = kept(w[i], melody, pick, m[src[m] == 0])
            w = w[ok]
        k = src[w[:, 1]]
        new = w[(k == 0) & (z["first"][w[:, 1]] if only_first else True)]
        rest = w[np.isin(k, [s for s in sources if s != 0])]
        # New songs are repeated until they are about `new_share` of the pool, whatever the dataset size.
        n = max(1, round(new_share * len(rest) / (1 - new_share) / len(new))) if len(rest) else 1
        w = np.concatenate([np.tile(new, (n, 1)), rest]) if len(rest) else new
        self.repeat, self.n_songs = n, len(np.unique(new[:, 1]))
        self.start, self.sid = torch.from_numpy(w[:, 0].copy()), torch.from_numpy(w[:, 1].copy())

    __len__ = Corpus.__len__

    def batch(self, idx):
        b = Corpus.batch(self, idx)
        if self.w is not None:  # how much each beat counts in the loss
            q = (self.start[idx][:, None] + torch.arange(self.L)).clamp(max=len(self.w) - 1)
            b["w"] = self.w[q]
        if self.cw is not None:
            b["w"] = b.get("w", 1) * self.cw[b["y"].clamp(min=0)]
        if self.shift is not None:
            from .keyfinder import roll
            q = self.start[idx][:, None] + torch.arange(self.L)
            q = torch.where(b["ok"], q, self.start[idx][:, None])
            d = self.shift[q] * (torch.rand(len(idx), 1) < self.mel_key)
            b["X"], b["y"] = roll(b["X"], b["y"], d)
        return b


class Long(Store):
    """Windows of up to L beats, each batch cut to its longest window and holding at most `room` beats.
    A window longer than 64 beats is drawn with probability 64 / length, so every source keeps the share of beats it has
    with 64-beat windows (Hooktheory entries are short and would otherwise nearly vanish).
    whole=True: every song that has a qualifying window is read from its first downbeat to its end, twice per epoch."""

    def __init__(self, *a, L=256, room=3200, whole=False, **kw):
        super().__init__(*a, L=L, **kw)
        self.room, self.whole = room, whole
        if whole:
            off = torch.cat([torch.zeros(1, dtype=torch.long), self.end])
            self.sid = self.sid.unique().repeat(2)
            self.start = torch.stack([off[i] + (self.pos[off[i]:off[i + 1]] == 0).nonzero()[0, 0] for i in self.sid.tolist()])
        self.len = (self.end[self.sid] - self.start).clamp(max=L)

    def batches(self, n):
        i = torch.randperm(len(self))[:n]
        if not self.whole:
            i = i[torch.rand(len(i)) < 64 / self.len[i]]
        i = i[(self.len[i] * (1 + 0.2 * torch.rand(len(i)))).argsort()]
        out, cur, top = [], [], 0
        for j, l in zip(i.tolist(), self.len[i].tolist()):
            if cur and max(top, l) * (len(cur) + 1) > self.room:
                out.append(torch.tensor(cur))
                cur, top = [], 0
            cur.append(j)
            top = max(top, l)
        out.append(torch.tensor(cur))
        return [out[k] for k in torch.randperm(len(out))]

    def steps(self, n):
        g = torch.random.get_rng_state()
        k = len(self.batches(n))
        torch.random.set_rng_state(g)
        return k

    def batch(self, idx):
        self.L = int(self.len[idx].max())
        return super().batch(idx)


class WholeSongs(Corpus):
    """Validation and test songs in one window each, a few songs at a time."""
    bs = 8

    def __init__(self, P):
        super().__init__(P, L=4096, hop=4096, level="loose", train=False, device=DEV)
        self.len = self.end[self.sid] - self.start

    def batch(self, idx):
        self.L = int(self.len[idx].max())
        return super().batch(idx)


# ---------------------------------------------------------------- models
GROUP = torch.full((84,), 3)  # 0 tonic, 1 predominant, 2 dominant, 3 chromatic root
for _r, _g in {0: 0, 9: 0, 4: 0, 2: 1, 5: 1, 7: 2, 11: 2}.items():
    GROUP[_r * 7:_r * 7 + 7] = _g


class FuncFirst(BeatTransformer):
    """Same size as the masked Transformer. After half the layers it predicts the harmonic function of every beat;
    the remaining layers read those predictions plus the melody and choose the Roman numeral."""

    def __init__(self, split=2, teacher=0.3, weight=0.5, **kw):
        super().__init__(masked=True, **kw)
        d = self.head.in_features
        self.split, self.teacher, self.weight = split, teacher, weight
        self.fn_norm, self.fn_head, self.fn_emb = torch.nn.LayerNorm(d), torch.nn.Linear(d, 4), torch.nn.Linear(4, d, bias=False)

    def forward(self, b, known=None, drop_genre=None):
        x = self.inp(b["X"])
        x = x + self.conv(x.transpose(1, 2)).transpose(1, 2) + self.pos(b["pos"]) + self.meter(b["meter"].clamp(0, 12))
        x = self.drop(x + self.chord(known if known is not None else torch.full_like(b["y"], 84)))
        for m in self.blocks[:self.split]:
            x = m(x, b["ok"])
        self.fn_logits = self.fn_head(self.fn_norm(x))
        f = self.fn_logits.softmax(-1)
        if self.training:  # some windows see the true functions, so the second half learns to rely on them
            y = b["y"]
            true = torch.nn.functional.one_hot(GROUP.to(y.device)[y.clamp(min=0)], 4).float()
            use = (torch.rand(len(y), 1, device=y.device) < self.teacher) & (y >= 0)
            f = torch.where(use[..., None], true, f)
        x = x + self.fn_emb(f)
        for m in self.blocks[self.split:]:
            x = m(x, b["ok"])
        return self.head(self.norm(x))

    def extra_loss(self, y):
        t = torch.where(y >= 0, GROUP.to(y.device)[y.clamp(min=0)], -100)
        return self.weight * torch.nn.functional.cross_entropy(self.fn_logits.flatten(0, 1), t.flatten(), ignore_index=-100)


class BiLSTM(BeatTransformer):
    """Same inputs, masked-chord training and size as J_ft, but the attention layers are replaced by a bidirectional LSTM."""

    def __init__(self, h=168, layers=3, drop=0.25):
        super().__init__(masked=True, drop=drop)
        d = self.head.in_features
        self.blocks = torch.nn.ModuleList()
        self.rnn = torch.nn.LSTM(d, h, layers, batch_first=True, bidirectional=True, dropout=drop)
        self.out = torch.nn.Linear(2 * h, d)

    def encode(self, b, known=None, drop_genre=None):
        x = self.inp(b["X"])
        x = x + self.conv(x.transpose(1, 2)).transpose(1, 2) + self.pos(b["pos"]) + self.meter(b["meter"].clamp(0, 12))
        x = self.drop(x + self.chord(known if known is not None else torch.full_like(b["y"], 84)))
        # Valid beats always come first in a window; packing stops the backward pass from reading the padding.
        q = torch.nn.utils.rnn.pack_padded_sequence(x, b["ok"].sum(1).cpu(), batch_first=True, enforce_sorted=False)
        r, _ = torch.nn.utils.rnn.pad_packed_sequence(self.rnn(q)[0], batch_first=True, total_length=x.shape[1])
        return self.norm(x + self.drop(self.out(r)))


# ---------------------------------------------------------------- partial credit
def credit_table():
    """CREDIT[true, predicted] in [0, 1]: 1 for the exact chord, otherwise half the share of common notes (needs two or
    more), plus 0.25 for the same function and 0.25 for the same root. C and A minor give 0.5; G and G7 give 0.875."""
    T, F_ = CHORD_TONES, FUNCTION.copy()
    F_[4 * 7 + 1] = 0  # iii counts as tonic
    both = T @ T.T
    jac = both / (T.sum(1)[:, None] + T.sum(1)[None] - both)
    root = np.arange(84) // 7
    C = 0.5 * jac * (both >= 2) + 0.25 * ((F_[:, None] == F_[None]) & (F_[:, None] >= 0)) + 0.25 * (root[:, None] == root[None])
    np.fill_diagonal(C, 1)
    return C.astype(np.float32)


def soft_targets(strength):
    """The true chord keeps 1 - strength. The rest is shared among the other chords by credit times the square root of
    how common each chord is, so it goes to likely substitutes (A minor for C) and not to rare ones (C minor for C).
    The chord frequencies are frozen in auto_chord_freq.json, so every run uses the same table."""
    f = ROOT / "auto_chord_freq.json"
    if not f.exists():
        y = np.load(STORE / "y.npy", mmap_mode="r")
        c = np.bincount(y[y >= 0], minlength=84)
        f.write_text(json.dumps((c / c.sum()).tolist()))
    S = credit_table() * np.sqrt(np.array(json.loads(f.read_text())))
    np.fill_diagonal(S, 0)
    n = S.sum(1, keepdims=True)
    S = np.where(n > 0, strength * S / np.maximum(n, 1e-12), strength / 84)
    S[np.diag_indices(84)] += 1 - S.sum(1)
    return torch.tensor(S, dtype=torch.float32)


# Each entry is trained in two stages: all sources with loose cleaning, then the new songs with medium cleaning (J_ft).
MODELS = {
    "J_ft_first": dict(only_first=True),   # training songs of the 1,281-song snapshot
    "J_ft": {},                            # every song available now
    "FuncFirst": dict(cls=FuncFirst),
    "BiLSTM": dict(cls=BiLSTM),
    "J_soft10": dict(soft=0.10),           # J_ft with partial-credit targets instead of uniform label smoothing
    "J_soft25": dict(soft=0.25),
    "J_timew": dict(data=dict(weights="w_timing")),  # beats with an odd chord change count 0.3 in the loss
    "J_bar": dict(data=dict(labels="y_bar")),        # a chord that lasts 3+ beats fills the bar, training labels only
    "J_var": dict(data=dict(variety=True)),          # new songs with under 4 chords, or one chord over half the song, are left out
    # Longer context: starts from J_ft's first stage (same run and seed) and does only the second stage, on 256-beat windows.
    "J_long": dict(L=256, joint="J_ft"),
    # J_long with common chords counting less: a beat's loss weight is (1 / frequency of its true chord) ** cw, averaging 1.
    # `class_weight` in fit is not used: it also weights the label smoothing, which pushes probability to very rare chords.
    "J_cw25": dict(L=256, joint="J_ft", data=dict(cw=0.25)),
    "J_cw50": dict(L=256, joint="J_ft", data=dict(cw=0.5)),
    # Half of the training windows use the key found from the melody alone; the best epoch is chosen with that key too.
    "J_key": dict(L=256, joint="J_ft", data=dict(mel_key=0.5), val="val_melkey"),
    "BiLSTM_key": dict(cls=BiLSTM, joint="BiLSTM", data=dict(mel_key=0.5), val="val_melkey"),
    # R10: the first stage also uses windows of up to 256 beats; then whole songs (J_full) or 256 beats (BiLSTM_long).
    "J_full": dict(long=256, whole=True),
    "BiLSTM_long": dict(cls=BiLSTM, long=256, L=256),
    # R12: J_long with one prediction per half bar; then also told where the melody repeats, or the tempo (p5a.halfbar).
    "J_half": dict(cls=HalfBar, L=256, joint="J_ft"),
    "J_half_rep": dict(cls=HalfBar, args=dict(rep=True), L=256, joint="J_ft"),
    "J_half_tempo": dict(cls=HalfBar, args=dict(tempo=True), L=256, joint="J_ft", tempo=True),
    # R13: J_ft's first stage and J_long's second stage in one go, on all songs, without the worst melodies, without random songs (p5a.r13).
    # Epochs of the second stage have as many windows as in R06, so more songs do not mean longer training.
    "J_all": dict(L=256, per_epoch=7734),
    "J_clean": dict(L=256, per_epoch=7734, data=dict(melody="clean")),
    "J_random": dict(L=256, per_epoch=7734, data=dict(melody="random")),
}


def make(name):
    c = MODELS[name]
    m = (c["cls"](**c.get("args", {})) if "cls" in c else BeatTransformer(masked=True)).to(DEV)
    if "soft" in c:
        m.soft = soft_targets(c["soft"]).to(DEV)
    return m


def evals():
    return pickle.loads((STORE / "eval.pkl").read_bytes())


def corpus(P, L=64, whole=False):
    if whole:
        return WholeSongs(P)
    return Corpus(P, L=L, hop=L // 2, level="loose", train=False, device=DEV)  # every beat is predicted about twice


def train(run, name, seed):
    torch.set_num_threads(1)
    tag = f"auto/{run}/{name}@s{seed}"
    for d in (CKPT, RUNS):
        (d / f"auto/{run}").mkdir(parents=True, exist_ok=True)
    first, extra = MODELS[name].get("only_first", False), MODELS[name].get("data", {})
    if "melody" in extra:
        extra = dict(extra, pick=seed)
    L, joint = MODELS[name].get("L", 64), MODELS[name].get("joint")
    va = corpus(evals()[MODELS[name].get("val", "val")], L)
    torch.manual_seed(seed)
    m = make(name)
    if joint:
        c = torch.load(CKPT / f"auto/{run}/{joint}@s{seed}_joint.pt", weights_only=False)
        b = Store([0], "medium", first, L=L, **extra)
        if MODELS[name].get("tempo"):
            add_tempo(b), add_tempo(va, va.songs)
        k = L // 64  # as many beats and steps per epoch as with 64-beat windows
        _, _, r2, _, _ = fit(tag, b, va, m, epochs=14, patience=4, lr=2e-4, bs=64 // k, per_epoch=len(b) // k, seed=seed, init=c["model"], verbose=True)
        print("DONE", tag, f"tuned={r2['acc']:.4f} (ep {r2['epoch']}, {b.n_songs} songs)")
        return
    long, whole = MODELS[name].get("long"), MODELS[name].get("whole")
    a = (Long if long else Store)([0, 1, 2], "loose", first, new_share=0.35, L=long or 64, **extra)
    f = CKPT / f"{tag}_joint.pt"
    if f.exists():  # the first stage was already finished in an interrupted run
        c = torch.load(f, weights_only=False)
        r1 = c["result"]
        m.load_state_dict(c["model"])
    else:
        _, _, r1, _, _ = fit(tag + "_joint", a, corpus(evals()["val"], long or 64) if long or L > 64 else va, m, epochs=14, patience=4, per_epoch=20000, seed=seed, verbose=True)
    init, kw = {k: v.clone() for k, v in m.state_dict().items()}, {}
    if whole:
        b, va = Long([0], "medium", first, L=4096, whole=True, room=4096, **extra), corpus(evals()["val"], whole=True)
    elif long:  # same second stage as J_long
        b = Store([0], "medium", first, L=long, **extra)
        kw = dict(bs=64 * 64 // long, per_epoch=len(b) * 64 // long)
    else:
        b = Store([0], "medium", first, L=L, **extra)
        kw = dict(bs=64 * 64 // L, per_epoch=MODELS[name].get("per_epoch", len(b) * 64 // L))
    _, _, r2, _, _ = fit(tag, b, va, m, epochs=14, patience=4, lr=2e-4, seed=seed, init=init, verbose=True, **kw)
    print("DONE", tag, f"joint={r1['acc']:.4f} (ep {r1['epoch']}, repeat {a.repeat}) tuned={r2['acc']:.4f} (ep {r2['epoch']}, {b.n_songs} songs)")


def save_scores(f, R):
    """Adds results to scores.json under a lock, so several scoring processes can run at the same time."""
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(f.read_text()) if f.exists() else {}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({**old, **R}))
        tmp.replace(f)


def test(run, names, mix_only=False):
    """Validation decides; the test column is only reported. Saves per-song counts for paired intervals.
    One process per model can run at once; then `mix` scores the average of models that were already tested."""
    torch.set_num_threads(2)
    E = evals()
    C, CREDIT = {k: corpus(v) for k, v in E.items()}, credit_table()
    f = RUNS / f"auto/{run}/scores.json"
    R = {}
    def add(stem, t, out, c):
        r, s = score(out, c.songs)
        for z, (p, _), g in zip(s, out, c.songs):  # partial credit, reported next to exact accuracy
            z["credit"] = float(CREDIT[g["y"][g["eval"]], p[g["eval"]]].sum())
            m = g["eval"] & ~odd_beats(g["y"], g["pos"], g["meter"])  # leaves out beats whose own label looks misplaced
            z["hit_firm"], z["n_firm"] = float((p == g["y"])[m].sum()), float(m.sum())
        r["acc_firm"] = sum(z["hit_firm"] for z in s) / sum(z["n_firm"] for z in s)
        r["credit"] = sum(z["credit"] for z in s) / r["n_beats"]
        R[f"{stem}|{t}"] = dict(result=r, songs=[{q: float(v) for q, v in z.items()} for z in s])

    mix = {}
    for n in names:
        total, files = {}, sorted((CKPT / f"auto/{run}").glob(f"{n}@s[0-9].pt"))
        avg = AUTO / run / f"avg_{n}.pkl"  # seed-averaged probabilities, reused by `mix`
        if mix_only:
            for t, q in pickle.loads(avg.read_bytes()).items():
                mix.setdefault(t, (C[t.removesuffix("_shuffled")], []))[1].append(q)
            continue
        L, whole = MODELS[n].get("L", 64), MODELS[n].get("whole", False)
        Cn = C if L == 64 and not whole else {k: corpus(v, L, whole) for k, v in E.items()}
        if MODELS[n].get("tempo"):
            Cn = {k: add_tempo(c, c.songs) for k, c in Cn.items()}
        for p in files:
            m = make(n)
            m.load_state_dict(torch.load(p, weights_only=False)["model"])
            for k, c in Cn.items():
                for t, kw in ((k, {}),) + (((k + "_shuffled", dict(shuffle=True)),) if k in ("val", "test") else ()):
                    out = predict(m, c, **kw)
                    add(p.stem, t, out, c)
                    q = [np.exp(l) / len(files) for _, l in out]
                    total[t] = (c, q if t not in total else [a + b for a, b in zip(total[t][1], q)])
            print(p.stem, {k: round(R[f"{p.stem}|{k}"]["result"]["acc"], 4) for k in ("val", "test", "test_melkey", "test_shuffled")}, flush=True)
        avg.write_bytes(pickle.dumps({t: q for t, (_, q) in total.items()}))
        for t, (c, q) in total.items():  # one prediction from the average probability of the seeds
            add(f"{n}_avg@s0", t, [(a.argmax(-1), np.log(a + 1e-12)) for a in q], c)
            mix.setdefault(t, (c, []))[1].append(q)
        print(f"{n}_avg", {k: round(R[f"{n}_avg@s0|{k}"]["result"]["acc"], 4) for k in ("val", "test", "test_melkey")}, flush=True)
    if len(names) > 1:  # all models together, each model's seed average counting once
        m = "+".join(names)
        for t, (c, Q) in mix.items():
            add(f"{m}@s0", t, [(a.argmax(-1), np.log(a + 1e-12)) for a in (sum(z) / len(Q) for z in zip(*Q))], c)
        print(m, {k: round(R[f"{m}@s0|{k}"]["result"]["acc"], 4) for k in ("val", "test", "test_melkey")}, flush=True)
    save_scores(f, R)


def baselines(run):
    from .baselines import HMM, Majority
    z = np.load(STORE / "index.npz")
    X, y, pos = (np.load(STORE / f"{k}.npy", mmap_mode="r") for k in ("X", "y", "pos"))
    tr = []
    for i in np.unique(z["medium"][z["source"][z["medium"][:, 1]] == 0][:, 1]):
        a, b = z["off"][i], z["off"][i + 1]
        m = np.zeros(b - a, bool)
        for s in z["medium"][z["medium"][:, 1] == i][:, 0]:
            m[s - a:s - a + 64] = True
        tr.append(dict(y=y[a:b], pos=pos[a:b], X=X[a:b], eval=m & (y[a:b] >= 0)))
    E, f = evals(), RUNS / f"auto/{run}/scores.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    R = json.loads(f.read_text()) if f.exists() else {}
    for n, m in (("majority", Majority()), ("hmm", HMM(0.5))):
        m.fit(tr)
        for k in ("val", "test"):
            r, s = score([m.predict(p) for p in E[k]], E[k])
            R[f"{n}|{k}"] = dict(result=r, songs=[{q: float(v) for q, v in z_.items()} for z_ in s])
            print(n, k, round(r["acc"], 4))
    f.write_text(json.dumps(R))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "split":
        make_split()
    elif cmd == "build":
        build(a[0])
        timing()
    elif cmd == "timing":
        timing()
    elif cmd == "train":
        train(a[0], a[1], int(a[2]))
    elif cmd == "test":
        test(a[0], a[1:])
    elif cmd == "mix":
        test(a[0], a[1:], mix_only=True)
    elif cmd == "baselines":
        baselines(a[0])
