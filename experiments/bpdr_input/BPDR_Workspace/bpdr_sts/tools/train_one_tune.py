"""Train One Tune on the processor. python tools/train_one_tune.py NAME [--streams split|mixed] [--seed 0] [--minutes 60] [--overfit]"""
import argparse, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
from bpdr_sts import one_tune as O, one_tune_data as D
OUT = R / "results/one_tune"

def full_speed():
    """Windows slows background programs and may sleep; ask it not to, for this program only and only while it runs."""
    if sys.platform != "win32": return
    import ctypes
    class S(ctypes.Structure): _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; s = S(1, 1, 0); k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(s), ctypes.sizeof(s)); k.SetThreadExecutionState(ctypes.c_uint(0x80000001))

def stream(maker, rng, size):
    """Batches of similar length: less padding, so faster. The examples themselves are not changed."""
    while True:
        L = sorted((maker.one(rng) for _ in range(8 * size)), key=lambda e: len(e["note"]))
        for i in rng.permutation(8): yield D.collate(L[i * size:(i + 1) * size])

def from_pool(folder, rng, size):
    import pickle
    L = [e for f in sorted(folder.glob("part_*.pkl")) for e in map(D.same_frame, pickle.loads(f.read_bytes())) if e]; agree = lambda e: float((np.round(e["pit"][:, 7] * 6).astype(int) + O.HALF == e["note"])[e["act"] == O.KEEP].mean())
    good = [e for e in L if e["clue"] == O.HUM and agree(e) > .9]; L = L + good; print("pool", len(L), "of these good hums shown twice", len(good), flush=True)      # so that good humming is not "repaired" away
    while True:
        o = np.concatenate([p[np.argsort([len(L[i]["note"]) for i in p], kind="stable")] for p in np.array_split(rng.permutation(len(L)), max(1, len(L) // (16 * size)))]); B = [o[i:i + size] for i in range(0, len(o) - size + 1, size)]
        for i in rng.permutation(len(B)): yield D.collate([L[j] for j in B[i]])

def losses(m, b):
    h = m.encode(b["tim"], b["pit"], b["clue"], b["pad"]); K, B = m.globals(h, b["pad"], b["tim"], b["pit"], b["clue"]); A, N, L = m.decode(h, b["pit"], b["clue"], b["pad"], *O.shift(b["note"], b["act"], b["length"], b["first"])); ok = ~b["pad"]; keep = ok & (b["act"] == O.KEEP); hum = b["clue"] != O.NONE
    ce = lambda lg, y, w: (F.cross_entropy(lg.transpose(1, 2), y, reduction="none") * w).sum() / w.sum().clamp(min=1)
    bar = F.cross_entropy(B, b["first"], reduction="none"); bar = (bar * b["bar_ok"]).sum() / b["bar_ok"].sum().clamp(min=1); key = F.cross_entropy(K, b["key"], reduction="none"); key = (key * hum).sum() / hum.sum().clamp(min=1)
    l = dict(note=ce(N, b["note"], keep.float()), act=ce(A, b["act"], ok.float()), length=ce(L, b["length"], keep.float()), bar=bar, key=key); acc = {}
    for c, nm in enumerate(("speech", "hum", "ready")):
        w = keep & (b["clue"] == c)[:, None]; acc[nm] = (int(((N.argmax(-1) == b["note"]) & w).sum()), int(w.sum()), float((F.cross_entropy(N.transpose(1, 2), b["note"], reduction="none") * w).sum()))
    l["key_right"] = ((K.argmax(-1) == b["key"]) * hum).sum() / hum.sum().clamp(min=1); extra = .3 * ce(m.first_guess(h, b["pit"], b["clue"]), b["note"], keep.float()) if m.cfg.hints else 0.0
    return l["note"] + .5 * l["act"] + .4 * l["length"] + .1 * bar + .3 * key + extra, l, acc

def evaluate(m, batches):
    m.eval(); t = {}; q = {}
    with torch.no_grad():
        for b in batches:
            _, l, a = losses(m, b)
            for k, v in l.items(): t.setdefault(k, []).append(float(v))
            for k, v in a.items(): q[k] = tuple(x + y for x, y in zip(q.get(k, (0, 0, 0)), v))
    m.train(); return {**{k: round(float(np.mean(v)), 4) for k, v in t.items()}, **{f"{k}_note_right": round(v[0] / max(v[1], 1), 4) for k, v in q.items()}, **{f"{k}_note_loss": round(v[2] / max(v[1], 1), 4) for k, v in q.items()}}

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("name"); p.add_argument("--streams", default="split"); p.add_argument("--seed", type=int, default=0); p.add_argument("--minutes", type=float, default=60); p.add_argument("--steps", type=int, default=0); p.add_argument("--threads", type=int, default=8); p.add_argument("--batch", type=int, default=48); p.add_argument("--pool", default="", help="folder made by tools/make_tune_pool.py: bigger training set with the rule method's opinion"); p.add_argument("--width", type=int, default=96); p.add_argument("--lr", type=float, default=6e-4); p.add_argument("--overfit", action="store_true"); a = p.parse_args()
    full_speed(); torch.set_flush_denormal(True); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); OUT.mkdir(parents=True, exist_ok=True); d = OUT / a.name
    if (d / "best.pt").exists() and not a.overfit: sys.exit(f"{d} already holds a trained model. Choose another name.")
    d.mkdir(exist_ok=True); tunes = D.load_tunes(); S = D.split_songs(tunes); hums = [] if a.pool else D.real_hums(tunes, S["train"]); tr = D.Maker(tunes, S["train"], hums); D.HINTS = bool(a.pool); dh = D.real_hums(tunes, S["dev"]); dv = D.Maker(tunes, S["dev"], dh)
    print({k: len(v) for k, v in S.items()}, "train tunes", len(tr.k), "notes", sum(len(v["on"]) for v in tr.t.values()), "real train hums", len(hums), "dev tunes", len(dv.k), "real dev hums", len(dh), flush=True); (OUT / "split.json").write_text(json.dumps(S))
    m = O.OneTune(O.Config(streams=a.streams, d=a.width, hints=bool(a.pool), drop=0.0 if a.overfit else .15)); print("parameters", sum(q.numel() for q in m.parameters()), flush=True); rng = np.random.default_rng(1000 + a.seed); erng = np.random.default_rng(7); D_ = [D.collate([dv.one(erng) for _ in range(48)]) for _ in range(12)]
    fixed = [D.collate([tr.one(rng) for _ in range(20)])] if a.overfit else None; opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=.03); feed = from_pool(OUT / a.pool, rng, a.batch) if a.pool else stream(tr, rng, a.batch); t0 = time.time(); best = 1e9; log = []; step = 0; end = a.steps or 10 ** 9; run = []
    while step < end and time.time() - t0 < a.minutes * 60:
        frac = step / a.steps if a.steps else (time.time() - t0) / (a.minutes * 60); lr = a.lr * min(1, (step + 1) / 200) * (.5 + .5 * math.cos(math.pi * min(1, frac))) if not a.overfit else a.lr
        for g in opt.param_groups: g["lr"] = lr
        b = fixed[0] if fixed else next(feed); l, _, _ = losses(m, b); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); run.append(float(l)); step += 1
        if step % (50 if a.overfit else 250) == 0:
            e = evaluate(m, fixed or D_); tot = e["note"] + .5 * e["act"] + .4 * e["length"] + .2 * e["key"]; log.append(dict(step=step, minutes=round((time.time() - t0) / 60, 2), train=round(float(np.mean(run)), 4), dev_total=round(tot, 4), **e)); run = []; print(json.dumps(log[-1]), flush=True); (d / "log.json").write_text(json.dumps(log, indent=1))
            if tot < best and not a.overfit: best = tot; O.save(m, d / "best.pt", step=step, seed=a.seed, dev_total=tot)
    print("finished", step, "steps in", round((time.time() - t0) / 60, 1), "min; best dev", round(best, 4), flush=True)
