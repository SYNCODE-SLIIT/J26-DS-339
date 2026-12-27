"""Singing rescue for untrained singers: keep the user's own tune and timing, move off-key notes to the likely intended ones.

Steps: (1) split the pitch contour into notes, (2) jointly choose tuning, key and one semitone per note with a probabilistic search,
(3) shift each note (less when unsure), reduce slow wobble/glide but keep vibrato, (4) resynthesise with TD-PSOLA. Nothing is trained.
The search returns the most *plausible* notes; it cannot know what the singer meant when an attempt is far off.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# How often each scale degree is used in melodies (Temperley's key profiles).
PROFILES = {
    "major": np.array([.748, .060, .488, .082, .670, .460, .096, .715, .104, .366, .057, .400]),
    "minor": np.array([.712, .084, .474, .618, .049, .460, .105, .747, .404, .067, .133, .330]),
}
REF_HZ = 440.0


@dataclass(frozen=True)
class RepairConfig:
    min_note_s: float = 0.08
    split_penalty: float = 6.0        # cost of adding a note boundary
    split_scale_cents: float = 50.0
    sigma_abs_cents: float = 70.0     # spread of a note around the singer's tuning
    sigma_rel_cents: float = 60.0     # spread of the change in error between neighbouring notes
    key_weight: float = 1.0           # soft key preference: accidentals stay possible
    step_weight: float = 0.05         # mild preference for small melodic steps, per semitone
    steady_strength: float = 0.6      # share of slow wobble/glide removed inside a note
    confident_margin: float = 1.0     # below this a note is reported as "unsure"
    certainty_power: float = 1.0      # >1 trusts the best note more; 1 = plain probability-weighted average
    in_tune_median_cents: float = 15.0
    in_tune_p90_cents: float = 30.0


@dataclass(frozen=True)
class RepairedNote:
    onset_s: float
    offset_s: float
    sung_cents: float      # re A440
    target_cents: float
    shift_cents: float
    margin: float

    def to_dict(self) -> Dict[str, Any]:
        return {k: round(float(v), 3) for k, v in asdict(self).items()}


def _median3(x: np.ndarray, k: int = 5) -> np.ndarray:
    p = np.pad(x, k // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(p, k), axis=1)


def segment_notes(
    times_s: np.ndarray, cents: np.ndarray, voiced: np.ndarray, energy_db: Optional[np.ndarray] = None,
    cfg: RepairConfig = RepairConfig(),
) -> List[Tuple[int, int]]:
    """Split voiced runs into notes [i, j) by optimal piecewise-constant fitting; energy dips make a split cheaper."""
    v = np.asarray(voiced, bool) & np.isfinite(cents)
    if v.sum() < 5:
        return []
    dt = float(np.median(np.diff(times_s)))
    lmin = max(3, int(round(cfg.min_note_s / dt)))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], v.astype(int), [0]])))
    out: List[Tuple[int, int]] = []
    for a, b in zip(edges[::2], edges[1::2]):
        n = b - a
        if n < lmin:
            continue
        y = _median3(cents[a:b]) / cfg.split_scale_cents
        y = y - y.mean()
        beta = np.full(n + 1, cfg.split_penalty)
        if energy_db is not None:
            e = np.asarray(energy_db[a:b], float)
            w = max(2, int(round(0.08 / dt)))
            for i in range(w, n - w):
                dip = min(e[i - w:i].max(), e[i:i + w].max()) - e[i]
                beta[i] = cfg.split_penalty * float(np.clip(1.0 - dip / 12.0, 0.15, 1.0))
        c1 = np.concatenate([[0.0], np.cumsum(y)])
        c2 = np.concatenate([[0.0], np.cumsum(y * y)])
        best = np.full(n + 1, np.inf)
        best[0] = 0.0
        back = np.zeros(n + 1, int)
        for j in range(lmin, n + 1):
            i = np.arange(0, j - lmin + 1)
            L = j - i
            sse = (c2[j] - c2[i]) - (c1[j] - c1[i]) ** 2 / L
            tot = best[i] + sse + np.where(i > 0, beta[i], 0.0)
            k = int(np.argmin(tot))
            best[j], back[j] = tot[k], k
        j = n
        seg = []
        while j > 0:
            seg.append((a + int(back[j]), a + j))
            j = int(back[j])
        out.extend(reversed(seg))
    return out


def note_centres(cents: np.ndarray, notes: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Median pitch of the middle 60% of each note (ignores scoops and releases)."""
    return np.array([np.median(cents[i + (j - i) // 5: max(i + (j - i) // 5 + 1, j - (j - i) // 5)]) for i, j in notes])


def _lse(x: np.ndarray, axis: int) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(x - m).sum(axis=axis))


def decode_notes(centres: np.ndarray, durations_s: np.ndarray, cfg: RepairConfig = RepairConfig(),
                 onsets_s: Optional[np.ndarray] = None, key_hint: Optional[Tuple[int, str]] = None) -> Dict[str, Any]:
    """Weigh every key (24), tuning (10) and linear drift (5) together, then give each note its most probable semitone.

    ``key_hint`` = (tonic pitch class, "major"|"minor") fixes the key, e.g. when the app played it before recording.
    ``margin`` is the log-odds of the chosen semitone against the runner-up.
    """
    m = np.asarray(centres, float)
    n = len(m)
    w = np.clip(np.asarray(durations_s, float) / 0.25, 0.4, 1.0)
    pos = np.linspace(-0.5, 0.5, n) if onsets_s is None or np.ptp(onsets_s) <= 0 else (onsets_s - onsets_s[0]) / np.ptp(onsets_s) - 0.5
    cand = np.round(m / 100.0)[:, None] + np.arange(-2, 3)[None, :]          # n x 5
    pc = (cand.astype(int) + 9) % 12
    keys = [(k, md) for md in PROFILES for k in range(12)]
    if key_hint is not None:
        keys = [(int(key_hint[0]) % 12, key_hint[1])]
    key_lp = np.stack([cfg.key_weight * np.log(PROFILES[md][(pc - k) % 12] / PROFILES[md].max()) for k, md in keys])  # K x n x 5
    hyp = np.array([(a, d) for a in np.arange(-50.0, 50.0, 10.0) for d in (-100.0, -50.0, 0.0, 50.0, 100.0)])
    err = m[None, :, None] - 100.0 * cand[None] - hyp[:, 0, None, None] - hyp[:, 1, None, None] * pos[None, :, None]   # H x n x 5
    loc = -w[None, :, None] * np.minimum(err ** 2 / (2 * cfg.sigma_abs_cents ** 2), 6.0)
    loc = loc[:, None] + w[None, None, :, None] * key_lp[None]              # H x K x n x 5
    prior = -np.abs(hyp[:, 1]) / 100.0
    tr = []
    for i in range(1, n):
        step = -cfg.step_weight * np.abs(cand[i][None, :] - cand[i - 1][:, None])                       # small steps are more common
        rel = -np.minimum((err[:, i][:, None, :] - err[:, i - 1][:, :, None]) ** 2 / (2 * cfg.sigma_rel_cents ** 2), 6.0)
        tr.append((step[None] + rel)[:, None])                               # H x 1 x 5 x 5
    f = np.empty_like(loc)
    g = np.zeros_like(loc)
    f[:, :, 0] = loc[:, :, 0]
    for i in range(1, n):
        f[:, :, i] = loc[:, :, i] + _lse(f[:, :, i - 1][..., None] + tr[i - 1], 2)
    for i in range(n - 2, -1, -1):
        g[:, :, i] = _lse(tr[i] + (loc[:, :, i + 1] + g[:, :, i + 1])[:, :, None, :], 3)
    total = _lse(f[:, :, -1], 2) + prior[:, None]                            # H x K
    post = np.exp(total - total.max())
    post /= post.sum()
    # Keep one tuning region so that all notes share the same reference, then average over keys and drifts.
    near = np.abs((hyp[:, 0][:, None] - hyp[:, 0][None, :])) <= 10.0
    mass = near @ post.sum(1)
    tau = float(hyp[int(np.argmax(mass)), 0])
    use = np.abs(hyp[:, 0] - tau) <= 10.0
    lp = (f + g + prior[:, None, None, None])[use].reshape(-1, n, 5)
    note_lp = _lse(lp, 0)
    pick = note_lp.argmax(1)
    srt = np.sort(note_lp, 1)
    pr = np.exp(cfg.certainty_power * (note_lp - note_lp.max(1, keepdims=True)))
    expected = (pr * 100.0 * cand).sum(1) / pr.sum(1)
    kp = post[use].sum(0)
    kb = int(np.argmax(kp))
    return {"semitones": cand[np.arange(n), pick].astype(int), "expected_cents": expected, "margin": srt[:, -1] - srt[:, -2], "key_pc": keys[kb][0],
            "key_mode": keys[kb][1], "key_probability": float(kp[kb] / kp.sum()), "tuning_cents": tau,
            "keys_ranked": [(int(keys[i][0]), keys[i][1], float(kp[i] / kp.sum())) for i in np.argsort(-kp, kind="stable")]}


def snap_notes(centres: np.ndarray) -> np.ndarray:
    """Simple baseline: nearest semitone after removing one circular-mean tuning offset."""
    ang = 2 * np.pi * np.asarray(centres, float) / 100.0
    tau = 100.0 * np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi)
    return np.round((np.asarray(centres) - tau) / 100.0).astype(int)


def plan_note_repair(
    times_s: np.ndarray, f0_hz: np.ndarray, voiced: np.ndarray, energy_db: Optional[np.ndarray] = None,
    cfg: RepairConfig = RepairConfig(), method: str = "context", strength: float = 1.0,
    key_hint: Optional[Tuple[int, str]] = None, segments: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Return per-frame correction (cents) plus note decisions. No audio is touched here."""
    t = np.asarray(times_s, float)
    f0 = np.asarray(f0_hz, float)
    v = np.asarray(voiced, bool) & np.isfinite(f0) & (f0 > 0)
    cents = np.where(v, 1200.0 * np.log2(np.where(v, f0, REF_HZ) / REF_HZ), np.nan)
    empty = {"applied": False, "correction_cents": np.zeros(len(t)), "notes": [], "key_pc": None, "key_mode": None, "key_probability": None, "tuning_cents": 0.0}
    notes = segments if segments is not None else segment_notes(t, cents, v, energy_db, cfg)
    if len(notes) < 2:
        return {**empty, "reason": "Fewer than two notes were found; left unchanged."}
    dt = float(np.median(np.diff(t)))
    m = note_centres(cents, notes)
    dur = np.array([(j - i) * dt for i, j in notes])
    dec = decode_notes(m, dur, cfg, np.array([t[i] for i, _ in notes]), key_hint)
    if method == "snap":
        semis, margin = snap_notes(m), np.full(len(m), 99.0)
    else:
        semis, margin = dec["semitones"], dec["margin"]
    dev = np.abs(100.0 * semis - m + dec["tuning_cents"])     # error inside the singer's own tuning
    # "context": move to the probability-weighted average pitch, so an unsure note barely moves. "hard": always a full semitone.
    target = dec["expected_cents"] if method == "context" else 100.0 * semis
    shift = (target - m) * float(strength)
    if method != "snap" and abs(dec["tuning_cents"]) <= 20 and np.median(dev) <= cfg.in_tune_median_cents and np.percentile(dev, 90) <= cfg.in_tune_p90_cents:
        return {**empty, "key_pc": dec["key_pc"], "key_mode": dec["key_mode"], "key_probability": dec["key_probability"], "tuning_cents": dec["tuning_cents"], "reason": "Already in tune; left unchanged."}
    unsure = margin < cfg.confident_margin

    corr = np.full(len(t), np.nan)
    win = max(3, int(round(0.20 / dt)) | 1)                   # one vibrato cycle or longer: vibrato averages out
    for (i, j), mi, s in zip(notes, m, shift):
        y = cents[i:j]
        slow = np.convolve(np.pad(y, win // 2, mode="edge"), np.ones(win) / win, mode="valid")
        corr[i:j] = s - cfg.steady_strength * float(strength) * np.clip(slow - mi, -200, 200)
    ok = np.isfinite(corr)
    corr = np.interp(np.arange(len(t)), np.flatnonzero(ok), corr[ok])
    k = max(3, int(round(0.05 / dt)) | 1)                     # 50 ms glide between notes
    corr = np.convolve(np.pad(corr, k // 2, mode="edge"), np.hanning(k + 2)[1:-1] / np.hanning(k + 2)[1:-1].sum(), mode="valid")
    out_notes = [RepairedNote(float(t[i]), float(t[j - 1] + dt), float(a), float(c), float(d), float(g))
                 for (i, j), a, c, d, g in zip(notes, m, target, shift, margin)]
    return {"applied": True, "correction_cents": corr, "notes": out_notes, "key_pc": int(dec["key_pc"]), "key_mode": dec["key_mode"], "key_probability": dec["key_probability"],
            "tuning_cents": dec["tuning_cents"], "n_unsure": int(unsure.sum()), "reason": "Notes moved to the likely intended pitches."}


def frame_energy_db(audio: np.ndarray, sr: int, times_s: np.ndarray, win_s: float = 0.03) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(np.asarray(audio, float) ** 2)])
    h = int(win_s * sr / 2)
    p = np.clip(np.round(np.asarray(times_s) * sr).astype(int), 0, len(audio))
    a, b = np.clip(p - h, 0, len(audio)), np.clip(p + h, 1, len(audio))
    return 10 * np.log10((c[b] - c[a]) / np.maximum(b - a, 1) + 1e-10)


def apply_correction(audio: np.ndarray, sr: int, times_s: np.ndarray, correction_cents: np.ndarray,
                     fmin: float = 65.0, fmax: float = 880.0) -> np.ndarray:
    """Apply a pitch correction curve with TD-PSOLA. Length and timing do not change."""
    import parselmouth
    from parselmouth.praat import call

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    manip = call(parselmouth.Sound(x, sampling_frequency=float(sr)), "To Manipulation", 0.01, float(fmin), float(fmax))
    tier = call(manip, "Extract pitch tier")
    n = int(call(tier, "Get number of points"))
    if n < 2:
        return x.astype(np.float32)
    new = call("Create PitchTier", "note_repair", 0.0, len(x) / float(sr))
    for i in range(1, n + 1):
        tp, fp = float(call(tier, "Get time from index", i)), float(call(tier, "Get value at index", i))
        c = float(np.interp(tp, times_s, correction_cents))
        call(new, "Add point", tp, float(np.clip(fp * 2.0 ** (c / 1200.0), 50.0, 1200.0)))
    call([manip, new], "Replace pitch tier")
    y = np.asarray(call(manip, "Get resynthesis (overlap-add)").values[0], dtype=np.float32)
    y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y * (0.98 / peak)).astype(np.float32) if peak > 0.98 else y


def repair_singing(audio: np.ndarray, sr: int, times_s: np.ndarray, f0_hz: np.ndarray, voiced: np.ndarray,
                   strength: float = 1.0, cfg: RepairConfig = RepairConfig(), method: str = "context",
                   key_hint: Optional[Tuple[int, str]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Full repair of one recording. Returns the audio (untouched when already in tune) and a JSON-safe report."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    plan = plan_note_repair(times_s, f0_hz, voiced, frame_energy_db(x, sr, times_s), cfg, method, strength, key_hint)
    rep = {"applied": plan["applied"], "reason": plan["reason"], "key_pc": plan["key_pc"], "key_mode": plan["key_mode"], "key_probability": plan["key_probability"], "tuning_cents": plan["tuning_cents"],
           "strength": float(strength), "n_notes": len(plan["notes"]), "n_unsure": plan.get("n_unsure", 0),
           "median_abs_shift_cents": round(float(np.median([abs(n.shift_cents) for n in plan["notes"]])), 1) if plan["notes"] else 0.0,
           "notes": [n.to_dict() for n in plan["notes"]]}
    return (apply_correction(x, sr, times_s, plan["correction_cents"]) if plan["applied"] else x.copy()), rep
