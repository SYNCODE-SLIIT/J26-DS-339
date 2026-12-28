"""One training loop and one scorer for every neural model."""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import CKPT, RUNS
from .metrics import song_stats, summarize
from .models import CRF, BeatTransformer, NoteEncDec, n_params

# Autoruns set P5A_DEV=cpu so the GPU stays free for the song extraction.
DEV = os.environ.get("P5A_DEV") or ("mps" if torch.backends.mps.is_available() else "cpu")


def roll_batch(b, k):
    """Transpose melody and chords of each window by k semitones (for the key-free model)."""
    X, B = b["X"], len(b["X"])
    i = (torch.arange(12, device=X.device)[None] - k[:, None]) % 12
    X = X.clone()
    for o in [0, 15, 30, 45, 60]:
        X[..., o:o + 12] = X[..., o:o + 12].gather(2, i[:, None].expand(B, X.shape[1], 12))
    y = b["y"]
    return dict(b, X=X, y=torch.where(y >= 0, ((y.clamp(min=0) // 7 + k[:, None]) % 12) * 7 + y.clamp(min=0) % 7, y))


@torch.no_grad()
def predict(model, corpus, crf=None, steps=0, genre=None, guidance=1.0, shuffle=False, seed=0):
    """Per-song log-probabilities and predictions, averaging the overlapping windows that cover each beat."""
    model.eval()
    N = len(corpus.y)
    acc = torch.zeros(N, 84, device=DEV)
    cnt = torch.zeros(N, 1, device=DEV)
    gen = torch.Generator().manual_seed(seed)
    for idx in torch.arange(len(corpus), device=DEV).split(getattr(corpus, "bs", 256)):
        b = corpus.batch(idx)
        if genre is not None:
            b["genre"] = genre.to(DEV)[None].expand(len(idx), -1)
        if shuffle:
            j = torch.randperm(len(idx), generator=gen).to(DEV)
            b["X"] = b["X"][j]
            if "notes" in b:
                b["notes"], b["note_ok"] = b["notes"][j], b["note_ok"][j]
        lg = model(b)
        if guidance != 1.0:
            un = model(b, drop_genre=torch.ones(len(idx), dtype=torch.bool, device=DEV))
            lg = un + guidance * (lg - un)
        if steps:
            lg = iterative(model, b, steps)
        ok = b["ok"]
        q = corpus.start[idx][:, None] + torch.arange(ok.shape[1], device=DEV)
        acc.index_add_(0, q[ok], lg.log_softmax(-1)[ok])
        cnt.index_add_(0, q[ok], torch.ones(int(ok.sum()), 1, device=DEV))
    lp = (acc / cnt.clamp(min=1)).log_softmax(-1)
    out = []
    for i in range(len(corpus.songs)):
        a, z = corpus.off[i], corpus.off[i + 1]
        l = lp[a:z]
        p = crf.cpu().decode(l.cpu(), corpus.pos[a:z].cpu()) if crf is not None else l.argmax(-1)
        out.append((p.cpu().numpy(), l.cpu().numpy()))
    if crf is not None:
        crf.to(DEV)
    return out


@torch.no_grad()
def iterative(model, b, steps):
    """Mask-predict: keep the most confident beats as context, re-predict the rest."""
    known = torch.full_like(b["y"], 84)
    lg = model(b, known=known)
    T = b["ok"].sum(1)
    for s in range(1, steps):
        conf, c = lg.softmax(-1).max(-1)
        rank = conf.masked_fill(~b["ok"], -1).argsort(1, descending=True).argsort(1)
        known = torch.where(rank < (T * s / steps)[:, None], c, 84)
        new = model(b, known=known)
        # A beat never sees its own guess: kept beats retain the logits they were chosen with.
        lg = torch.where((known == 84)[..., None], new, lg)
    return lg


def score(out, songs):
    S, C = zip(*[song_stats(p, s["y"], s["eval"], lp) for (p, lp), s in zip(out, songs) if s["eval"].any()])
    return summarize(S, C), list(S)


def make_model(kind="beat", **kw):
    return (NoteEncDec if kind == "note" else BeatTransformer)(**kw).to(DEV)


def fit(name, train, val, model, epochs=30, lr=6e-4, bs=64, wd=0.05, smooth=0.05, crf=False, class_weight=0.0,
        change_weight=0.0, transpose=False, genre_drop=0.15, patience=6, seed=0, init=None, per_epoch=None,
        select="acc", save=True, verbose=False):
    """Trains, keeps the best validation epoch by `select`, returns (model, crf, summary, song_stats, history)."""
    torch.manual_seed(seed)
    if init is not None:
        own = model.state_dict()
        model.load_state_dict({k: v for k, v in init.items() if k in own and own[k].shape == v.shape}, strict=False)
    for c in (train, val):
        if isinstance(model, NoteEncDec) and c.rel is None:
            c.note_table(DEV)
    layer = CRF().to(DEV) if crf else None
    ps = list(model.parameters()) + (list(layer.parameters()) if crf else [])
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=wd)
    n = min(per_epoch or len(train), len(train))
    own = getattr(train, "batches", None)  # a corpus may group its own windows into batches (longer windows of mixed length)
    steps = train.steps(n) if own else max(n // bs, 1)
    total = epochs * steps
    warm = min(200, total // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(warm, 1), 0.5 * (1 + np.cos(np.pi * min(s / total, 1))) + 0.02))
    w = None
    if class_weight:
        cnt = torch.bincount(train.y[train.y >= 0], minlength=84).float()
        w = (cnt.sum() / cnt.clamp(min=50)).pow(class_weight)
        w = w / (w * cnt).sum() * cnt.sum()
    best, hist, t0 = None, [], time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for idx in own(n) if own else torch.randperm(len(train))[:n].to(DEV).split(bs):
            b = train.batch(idx)
            if transpose:
                b = roll_batch(b, torch.randint(0, 12, (len(idx),), device=DEV))
            kw = {}
            if getattr(model, "genre_mode", None):
                kw["drop_genre"] = torch.rand(len(idx), device=DEV) < genre_drop
            y = b["y"]
            if getattr(model, "masked", False):
                r = torch.rand(len(idx), 1, device=DEV)
                r = torch.where(torch.rand(len(idx), 1, device=DEV) < 0.4, torch.ones_like(r), r)
                hide = (torch.rand(y.shape, device=DEV) < r) | (y < 0)
                kw["known"] = torch.where(hide, 84, y)
                y = torch.where(hide, y, -100)
            lg = model(b, **kw)
            if crf:
                loss = layer.nll(lg, y, b["pos"], b["ok"]) + 0.3 * F.cross_entropy(lg.flatten(0, 1), y.flatten(), ignore_index=-100)
            else:
                soft = getattr(model, "soft", None)
                if soft is None:
                    l = F.cross_entropy(lg.flatten(0, 1), y.flatten(), weight=w, ignore_index=-100, label_smoothing=smooth, reduction="none")
                else:  # partial credit: row y of `soft` is the target distribution for true chord y
                    l = -(soft[y.clamp(min=0)] * lg.log_softmax(-1)).sum(-1).flatten()
                m = (y >= 0).float()
                if "w" in b:
                    m = m * b["w"]
                if change_weight:
                    m[:, 1:] *= 1 + change_weight * ((y[:, 1:] != y[:, :-1]) & (y[:, :-1] >= 0))
                loss = (l * m.flatten()).sum() / m.sum().clamp(min=1)
            if hasattr(model, "extra_loss"):
                loss = loss + model.extra_loss(y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            sch.step()
            tot += loss.detach()
        r, S = score(predict(model, val, crf=layer), val.songs)
        hist.append(dict(epoch=ep + 1, loss=float(tot) / steps, **r))
        if verbose:
            print(ep + 1, {k: round(hist[-1][k], 4) for k in ("loss", "acc", "root", "change_f1", "nll")}, round(time.time() - t0))
        v = -r["nll"] if select == "nll" else r[select]
        if best is None or v > best[0]:
            best = (v, ep + 1, r, S, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()},
                    {k: t.detach().cpu().clone() for k, t in layer.state_dict().items()} if crf else None)
        elif ep + 1 - best[1] >= patience:
            break
    model.load_state_dict(best[4])
    if crf:
        layer.load_state_dict(best[5])
    r = dict(name=name, epoch=best[1], params=n_params(model), windows=len(train), seed=seed, secs=round(time.time() - t0), **best[2])
    if save:
        torch.save(dict(model=best[4], crf=best[5], result=r), CKPT / f"{name}.pt")
        (RUNS / f"{name}.json").write_text(json.dumps(dict(result=r, history=hist, songs=[{k: float(x) for k, x in s.items()} for s in best[3]])))
    return model, layer, r, best[3], hist
