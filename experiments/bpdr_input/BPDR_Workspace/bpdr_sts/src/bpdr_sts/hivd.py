"""Genre-Adaptive Harmony-Implicative Vocal Decoding (HIVD).

Formulates score-free vocal musicalization as a joint prosody-faithfulness and
harmonic-implicability beam-search decoding problem over the BPDR-STS diatonic
degree lattice, using self-contained music-theoretic chord-template energy
E_harm(d | g) without querying downstream chord models (zero circularity).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .models import DIATONIC_DEGREE_OFFSETS

HARMONIC_FOCUS_WEIGHTS: Dict[str, float] = {
    "natural": 0.5,
    "balanced": 1.4,
    "tight": 2.4,
}

# Genre-adaptive chord templates over relative pitch classes 0..11
_GENRE_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "pop": {
        "names": ("I", "ii", "iii", "IV", "V", "vi", "vii°"),
        "pcs": (
            frozenset({0, 4, 7}),
            frozenset({2, 5, 9}),
            frozenset({4, 7, 11}),
            frozenset({5, 9, 0}),
            frozenset({7, 11, 2}),
            frozenset({9, 0, 4}),
            frozenset({11, 2, 5}),
        ),
        "cadence_pcs": frozenset({0, 4, 7}),
        "strong_transitions": {
            (0, 4), (0, 3), (0, 5), (3, 4), (3, 0), (4, 0), (4, 5), (5, 3), (5, 4), (1, 4),
        },
    },
    "jazz": {
        "names": ("Imaj7", "ii7", "iii7", "IVmaj7", "V7", "vi7", "viiø7"),
        "pcs": (
            frozenset({0, 4, 7, 11}),
            frozenset({2, 5, 9, 0}),
            frozenset({4, 7, 11, 2}),
            frozenset({5, 9, 0, 4}),
            frozenset({7, 11, 2, 5}),
            frozenset({9, 0, 4, 7}),
            frozenset({11, 2, 5, 9}),
        ),
        "cadence_pcs": frozenset({0, 4, 7, 11}),
        "strong_transitions": {
            (1, 4), (4, 0), (5, 1), (2, 5), (0, 5), (3, 4), (0, 3), (4, 2),
        },
    },
    "lofi": {
        "names": ("Imaj7", "ii7", "iii7", "IVmaj7", "V9sus", "vi7"),
        "pcs": (
            frozenset({0, 4, 7, 11}),
            frozenset({2, 5, 9, 0}),
            frozenset({4, 7, 11, 2}),
            frozenset({5, 9, 0, 4}),
            frozenset({7, 0, 2, 5}),
            frozenset({9, 0, 4, 7}),
        ),
        "cadence_pcs": frozenset({0, 4, 7, 9}),
        "strong_transitions": {
            (0, 3), (3, 0), (5, 3), (1, 4), (4, 0), (0, 5), (3, 4),
        },
    },
    "gospel": {
        "names": ("I", "ii7", "IV", "IVmaj7", "V7", "vi7", "V/V"),
        "pcs": (
            frozenset({0, 4, 7}),
            frozenset({2, 5, 9, 0}),
            frozenset({5, 9, 0}),
            frozenset({5, 9, 0, 4}),
            frozenset({7, 11, 2, 5}),
            frozenset({9, 0, 4, 7}),
            frozenset({2, 6, 9, 0}),
        ),
        "cadence_pcs": frozenset({0, 4, 7}),
        "strong_transitions": {
            (2, 0), (3, 0), (4, 0), (1, 4), (6, 4), (0, 2), (5, 1), (0, 4),
        },
    },
}


def _get_genre_lib(genre: str) -> Dict[str, Any]:
    key = (genre or "pop").strip().lower().replace("-", "")
    return _GENRE_TEMPLATES.get(key, _GENRE_TEMPLATES["pop"])


def _partition_windows(
    n: int,
    is_phrase_end: Sequence[bool],
    window_size: int = 4,
) -> List[Tuple[int, int]]:
    windows: List[Tuple[int, int]] = []
    start = 0
    for i in range(n):
        if (i - start + 1) >= window_size or (i < len(is_phrase_end) and bool(is_phrase_end[i])) or i == n - 1:
            windows.append((start, i + 1))
            start = i + 1
    return windows


def _partition_metric_windows(
    onsets_s: Sequence[float],
    durations_s: Sequence[float],
    bpm: float,
    meter: int = 4,
    warped_durations_s: Optional[Sequence[float]] = None,
) -> List[Tuple[int, int]]:
    """Group consecutive syllables into metric bar windows using post-warp midpoints."""
    n = len(onsets_s)
    if n == 0:
        return []
    bar_s = max(float(meter) * 60.0 / max(float(bpm), 1e-3), 1e-3)
    cum_extra = 0.0
    bar_ids: List[int] = []
    for i in range(n):
        orig_dur = max(0.02, float(durations_s[i])) if i < len(durations_s) else 0.15
        eff_dur = (
            max(0.02, float(warped_durations_s[i]))
            if (warped_durations_s is not None and i < len(warped_durations_s))
            else orig_dur
        )
        est_onset = float(onsets_s[i]) + cum_extra
        mid_s = est_onset + 0.5 * eff_dur
        cum_extra += eff_dur - orig_dur
        bar_ids.append(int(np.floor(max(0.0, mid_s) / bar_s)))

    windows: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if bar_ids[i] != bar_ids[start]:
            windows.append((start, i))
            start = i
    windows.append((start, n))
    return windows


def _window_stats(
    pcs: np.ndarray,
    weights: np.ndarray,
    lib: Dict[str, Any],
    beta: float = 4.0,
) -> Tuple[float, float, int, float]:
    """Compute (entropy, non_chord_penalty, best_chord_idx, best_fit) for one harmonic window."""
    templates = lib["pcs"]
    w_sum = max(float(np.sum(weights)), 1e-6)
    fits = np.empty(len(templates), dtype=float)
    for k, tpl in enumerate(templates):
        in_tpl = np.array([1.0 if int(pc) in tpl else 0.0 for pc in pcs], dtype=float)
        fits[k] = float(np.sum(weights * in_tpl) / w_sum)

    logits = beta * (fits - float(np.max(fits)))
    probs = np.exp(logits)
    probs /= float(np.sum(probs))
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)))) / max(float(np.log(len(templates))), 1e-6)

    best_idx = int(np.argmax(fits))
    best_fit = float(fits[best_idx])
    non_chord_penalty = 1.0 - best_fit
    return entropy, non_chord_penalty, best_idx, best_fit


def harmonic_implication_energy(
    degree_offsets: Sequence[float],
    durations_s: Sequence[float],
    prominences: Sequence[float],
    is_phrase_end: Sequence[bool],
    genre: str = "pop",
    window_size: int = 4,
    beta: float = 4.0,
    onsets_s: Optional[Sequence[float]] = None,
    bpm: Optional[float] = None,
    meter: int = 4,
    warped_durations_s: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Compute self-contained Genre-Adaptive Harmonic-Implication Energy E_harm(d | g)."""
    n = len(degree_offsets)
    use_beat_grid = onsets_s is not None and bpm is not None and float(bpm) > 0.0 and len(onsets_s) == n
    win_mode = "beat_grid" if use_beat_grid else "phrase"
    if n == 0:
        return 0.0, {
            "mean_triad_entropy": 0.0,
            "implied_chord_tone_fit": 1.0,
            "transition_cost": 0.0,
            "cadence_hit_rate": 1.0,
            "n_windows": 0,
            "window_mode": win_mode,
        }

    lib = _get_genre_lib(genre)
    pcs = np.array([int(round(d)) % 12 for d in degree_offsets], dtype=int)
    weights = np.array(
        [max(0.05, float(dur)) * (0.5 + float(prom)) for dur, prom in zip(durations_s, prominences)],
        dtype=float,
    )
    if use_beat_grid:
        windows = _partition_metric_windows(
            onsets_s, durations_s, float(bpm), meter=meter, warped_durations_s=warped_durations_s
        )
    else:
        windows = _partition_windows(n, is_phrase_end, window_size=window_size)

    entropies: List[float] = []
    non_chord: List[float] = []
    fits: List[float] = []
    best_chords: List[int] = []

    for lo, hi in windows:
        ent, nc, c_idx, fit = _window_stats(pcs[lo:hi], weights[lo:hi], lib, beta=beta)
        entropies.append(ent)
        non_chord.append(nc)
        fits.append(fit)
        best_chords.append(c_idx)

    # Functional window-to-window transition cost
    trans_costs: List[float] = []
    strong = lib["strong_transitions"]
    for a, b in zip(best_chords[:-1], best_chords[1:]):
        if a == b:
            trans_costs.append(0.05)
        elif (a, b) in strong:
            trans_costs.append(0.0)
        else:
            trans_costs.append(0.35)

    # Phrase-final cadence alignment cost
    cadence_pcs = lib["cadence_pcs"]
    end_indices = [i for i in range(n) if (i < len(is_phrase_end) and bool(is_phrase_end[i]))] or [n - 1]
    cad_hits = sum(1 for i in end_indices if int(pcs[i]) in cadence_pcs)
    cad_rate = float(cad_hits / max(len(end_indices), 1))
    cad_cost = 0.65 * (1.0 - cad_rate)

    mean_ent = float(np.mean(entropies))
    mean_nc = float(np.mean(non_chord))
    mean_trans = float(np.mean(trans_costs)) if trans_costs else 0.0
    total_energy = 0.55 * mean_ent + 1.00 * mean_nc + 0.40 * mean_trans + cad_cost

    return round(total_energy, 6), {
        "mean_triad_entropy": round(mean_ent, 4),
        "implied_chord_tone_fit": round(float(np.mean(fits)), 4),
        "transition_cost": round(mean_trans, 4),
        "cadence_hit_rate": round(cad_rate, 4),
        "n_windows": len(windows),
        "window_mode": win_mode,
    }


def decode_harmony_implicative(
    degree_logits: np.ndarray,
    pred_rel_semi: np.ndarray,
    speech_rel_semi: np.ndarray,
    durations_s: Sequence[float],
    prominences: Sequence[float],
    is_phrase_end: Sequence[bool],
    genre: str = "pop",
    harmonic_focus: str = "balanced",
    lambda_harm: Optional[float] = None,
    beam_size: int = 16,
    lambda_prosody: float = 0.75,
    lambda_leap: float = 0.30,
    lambda_monotone: float = 0.65,
    window_size: int = 4,
    onsets_s: Optional[Sequence[float]] = None,
    bpm: Optional[float] = None,
    meter: int = 4,
    warped_durations_s: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Beam-search decode a prosody-faithful, harmony-implicative melodic pitch sequence."""
    grid = np.array(DIATONIC_DEGREE_OFFSETS, dtype=float)
    n = len(speech_rel_semi)
    use_beat_grid = onsets_s is not None and bpm is not None and float(bpm) > 0.0 and len(onsets_s) == n
    win_mode = "beat_grid" if use_beat_grid else "phrase"
    if n == 0:
        return np.zeros(0, dtype=np.float32), {
            "e_harm_greedy": 0.0,
            "e_harm_hivd": 0.0,
            "e_harm_reduction": 0.0,
            "window_mode": win_mode,
        }

    focus_key = (harmonic_focus or "balanced").strip().lower()
    lam_h = float(lambda_harm) if lambda_harm is not None else HARMONIC_FOCUS_WEIGHTS.get(focus_key, 1.4)

    logits = np.asarray(degree_logits, dtype=float)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    # Greedy reference (standard BPDR-STS argmax over diatonic lattice)
    greedy_idx = np.argmax(log_probs, axis=-1)
    greedy_deg = grid[greedy_idx]
    e_greedy, greedy_stats = harmonic_implication_energy(
        greedy_deg,
        durations_s,
        prominences,
        is_phrase_end,
        genre=genre,
        window_size=window_size,
        onsets_s=onsets_s,
        bpm=bpm,
        meter=meter,
        warped_durations_s=warped_durations_s,
    )

    if lam_h <= 0.0:
        return greedy_deg.astype(np.float32), {
            "genre": genre,
            "harmonic_focus": focus_key,
            "lambda_harm": lam_h,
            "e_harm_greedy": e_greedy,
            "e_harm_hivd": e_greedy,
            "e_harm_reduction": 0.0,
            **greedy_stats,
        }

    lib = _get_genre_lib(genre)
    strong = lib["strong_transitions"]
    pcs_grid = np.array([int(round(d)) % 12 for d in grid], dtype=int)
    weights = np.array(
        [max(0.05, float(dur)) * (0.5 + float(prom)) for dur, prom in zip(durations_s, prominences)],
        dtype=float,
    )

    if use_beat_grid:
        windows = _partition_metric_windows(
            onsets_s, durations_s, float(bpm), meter=meter, warped_durations_s=warped_durations_s
        )
    else:
        windows = _partition_windows(n, is_phrase_end, window_size=window_size)
    win_end_set = {hi - 1 for _, hi in windows}

    # Beam state: (score, path_indices, window_start_idx, prev_chord_idx)
    beams: List[Tuple[float, List[int], int, int]] = [(0.0, [], 0, -1)]

    for i in range(n):
        sp_delta = float(speech_rel_semi[i] - speech_rel_semi[i - 1]) if i > 0 else 0.0
        end_flag = bool(is_phrase_end[i]) if i < len(is_phrase_end) else (i == n - 1)
        win_closed = (i in win_end_set) or (i == n - 1)
        next_beams: List[Tuple[float, List[int], int, int]] = []

        # Prune candidate degrees per step to top-10 by model log-prob
        top_k_idx = np.argsort(log_probs[i])[::-1][:10]

        for score_prev, path, win_start, prev_chord_idx in beams:
            prev_deg = float(grid[path[-1]]) if path else float(pred_rel_semi[0])
            for k in top_k_idx:
                deg = float(grid[k])
                lp = float(log_probs[i, k])

                # Prosodic contour direction & regression faithfulness
                if i > 0:
                    d_mel = deg - prev_deg
                    if abs(sp_delta) > 0.4 and (d_mel * sp_delta < 0):
                        pros_err = 1.0 + 0.25 * abs(d_mel - sp_delta)
                    else:
                        pros_err = 0.12 * abs(d_mel - sp_delta)
                    leap_pen = max(0.0, abs(d_mel) - 7.0) * 0.45
                    mono_pen = 1.0 if abs(d_mel) < 0.1 else 0.0
                    if len(path) >= 2 and abs(d_mel) < 0.1 and abs(prev_deg - float(grid[path[-2]])) < 0.1:
                        mono_pen += 1.2
                else:
                    pros_err = 0.08 * abs(deg - float(speech_rel_semi[0]))
                    leap_pen = 0.0
                    mono_pen = 0.0

                new_path = path + [int(k)]
                harm_inc = 0.0
                next_prev_chord = prev_chord_idx

                if win_closed:
                    w_pcs = pcs_grid[new_path[win_start : i + 1]]
                    w_wts = weights[win_start : i + 1]
                    ent, nc, best_c_idx, _ = _window_stats(w_pcs, w_wts, lib)
                    harm_inc += 0.55 * ent + 1.00 * nc
                    if prev_chord_idx >= 0:
                        if prev_chord_idx == best_c_idx:
                            harm_inc += 0.40 * 0.05
                        elif (prev_chord_idx, best_c_idx) not in strong:
                            harm_inc += 0.40 * 0.35
                    if end_flag and int(pcs_grid[k]) not in lib["cadence_pcs"]:
                        harm_inc += 0.65
                    next_prev_chord = best_c_idx
                elif i > win_start:
                    w_pcs = pcs_grid[new_path[win_start : i + 1]]
                    w_wts = weights[win_start : i + 1]
                    _, nc_partial, _, _ = _window_stats(w_pcs, w_wts, lib)
                    harm_inc += 0.35 * nc_partial

                step_score = (
                    lp
                    - lambda_prosody * pros_err
                    - lambda_leap * leap_pen
                    - lambda_monotone * mono_pen
                    - lam_h * harm_inc
                )
                next_win_start = (i + 1) if win_closed else win_start
                next_beams.append((score_prev + step_score, new_path, next_win_start, next_prev_chord))

        next_beams.sort(key=lambda item: item[0], reverse=True)
        beams = next_beams[:beam_size]

    # Exact full-sequence re-ranking over the final beam candidates
    best_total = -1e18
    best_deg = greedy_deg
    best_stats = greedy_stats
    for b_score, path, _, _ in beams:
        cand_deg = grid[path]
        e_h, st = harmonic_implication_energy(
            cand_deg,
            durations_s,
            prominences,
            is_phrase_end,
            genre=genre,
            window_size=window_size,
            onsets_s=onsets_s,
            bpm=bpm,
            meter=meter,
            warped_durations_s=warped_durations_s,
        )
        # Penalize if beam collapsed to near-monotone
        istd = float(np.std(np.diff(cand_deg))) if len(cand_deg) >= 3 else 2.0
        mono_guard = max(0.0, 1.5 - istd) * 2.0
        final_obj = b_score - 0.35 * lam_h * e_h - mono_guard
        if final_obj > best_total:
            best_total = final_obj
            best_deg = cand_deg
            best_stats = st

    e_hivd, best_stats = harmonic_implication_energy(
        best_deg,
        durations_s,
        prominences,
        is_phrase_end,
        genre=genre,
        window_size=window_size,
        onsets_s=onsets_s,
        bpm=bpm,
        meter=meter,
        warped_durations_s=warped_durations_s,
    )
    return best_deg.astype(np.float32), {
        "genre": genre,
        "harmonic_focus": focus_key,
        "lambda_harm": lam_h,
        "beam_size": beam_size,
        "e_harm_greedy": e_greedy,
        "e_harm_hivd": e_hivd,
        "e_harm_reduction": round(e_greedy - e_hivd, 6),
        **best_stats,
    }
