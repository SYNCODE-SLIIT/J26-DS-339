"""VoI spec v2.1 development fit (Agent A). Development windows ONLY (Vocadito training-role, 39 windows).
No reserved split, no T2 run. Produces: reference-negative count, I_b validation (Spearman), LOSO tau at X=10%,
recall cost, deployed tau. Output: debate_room/voi_dev_fit.json. Run with the project venv python.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

WS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WS / "source"), str(WS), str(WS / "tools")]
from bpdr_input.studio import boundary, clean, evidence as E, question_engine as qe
from tools.benchmark_studio_vocadito import load_vocadito_windows, note_f1, notes_dicts_to_pairs
from tools.evaluate_aic_dev import _fit_temp_bias, _logit_arr

TOL = 0.050   # v2.2: ONE onset tolerance for label, reference-negative rule, oracle answers and scoring (B turn 53; 60 ms reported as sensitivity only)
EPS = 0.10    # policy listener-flip rate
X = 0.10      # max share of reference-negative candidates allowed to score >= tau

def evoi(p, impact):
    return impact * max(0.0, min(p, 1.0 - p) - EPS)

recs = []   # one per boundary candidate
for w in load_vocadito_windows():
    x, _ = E.load_mono(w["wav_path"], sr=E.SR, max_s=None)
    s0 = int(round(w["offset_s"] * E.SR)); s1 = s0 + int(round(w["duration_s"] * E.SR))
    win = x[s0:s1]; dur = len(win) / float(E.SR)
    xn = E.normalize(win); trk_o = E.pesto_track(xn)
    cl = clean.spectral_gate(win); trk_c = E.pesto_track(cl)
    use_clean, _ = clean.choose(trk_o, trk_c)
    prep = cl if use_clean else xn; trk = trk_c if use_clean else trk_o
    hints = boundary.extract_boundary_hints(trk, x=prep, sr=E.SR)
    cands = [c for c in qe.extract_ambiguity_candidates(trk, x=prep, sr=E.SR, boundary_hints=hints,
             span_diagnostics={"spans": []}, duration_s=dur) if c["factor"] == "boundary"]
    cands = qe.calibrate_candidate_probabilities(cands)
    a1 = w["refs"].get("A1", []); a2 = w["refs"].get("A2", a1)
    on1 = np.array([o for o, _ in a1]); on2 = np.array([o for o, _ in a2])
    base = sorted(float(p) for p in hints.get("peaks_s", []))
    gaps = np.diff([0.0] + base + [dur]); med = float(np.median(gaps)) if len(gaps) else 0.3
    ref_all = np.concatenate([on1, on2]) if len(on1) + len(on2) else np.array([])
    for c in cands:
        tb = float(c["boundary_s"])
        left = max([b for b in base if b < tb - 1e-6] + [0.0]); right = min([b for b in base if b > tb + 1e-6] + [dur])
        imp = 1.0 + min(1.0, (tb - left) / max(med, 1e-3)) + min(1.0, (right - tb) / max(med, 1e-3))
        y1 = float(len(on1) > 0 and np.min(np.abs(on1 - tb)) <= TOL)                 # calibration label (A1 only, as in code)
        ref_pos_any = bool(y1)  # v2.2: A1 only for label, negative set and oracle (B E2)
        # |Delta Note F1| of a wrong vs right answer on THIS candidate (oracle = A1)
        right_peaks = [p for p in base if abs(p - tb) > TOL] + ([tb] if y1 else [])
        wrong_peaks = [p for p in base if abs(p - tb) > TOL] + ([] if y1 else [tb])
        def nf(peaks):
            nd = boundary.notes_from_track_with_boundary_hints(trk, {"peaks_s": sorted(peaks)}, end_s=dur, sr=E.SR)
            return note_f1(notes_dicts_to_pairs(nd), a1)
        dF = abs(nf(right_peaks) - nf(wrong_peaks))
        recs.append(dict(singer=w["person"], raw_p=float(c["raw_p_model"]), y=y1, ref_pos=ref_pos_any, impact=imp, dF=dF))

singers = sorted({r["singer"] for r in recs})
raw = np.array([r["raw_p"] for r in recs]); y = np.array([r["y"] for r in recs])
sg = np.array([r["singer"] for r in recs])

def fit_cal(idx):
    return _fit_temp_bias(_logit_arr(raw[idx]), y[idx], [1.3, 0.0], [(0.3, 4.0), (-2.0, 2.0)])

def apply_cal(idx, t_hat, b_hat):
    z = np.clip((_logit_arr(raw[idx]) - b_hat) / max(0.25, t_hat), -20.0, 20.0)
    return 1 / (1 + np.exp(-z))

def loso_p(idx_set):
    """Leave-one-singer-out calibrated p for every candidate in idx_set (inner LOSO within that set)."""
    out = {}
    sset = sorted({sg[i] for i in idx_set})
    for t in sset:
        tr = [i for i in idx_set if sg[i] != t]; te = [i for i in idx_set if sg[i] == t]
        th, bh = fit_cal(tr)
        for i, p in zip(te, apply_cal(te, th, bh)): out[i] = float(p)
    return out

imp = np.array([r["impact"] for r in recs]); dF = np.array([r["dF"] for r in recs])
rho_pooled = spearmanr(imp, dF).correlation
neg = np.array([not r["ref_pos"] for r in recs])

def tau_from(scores_neg):
    """Smallest tau such that at most X of reference-negative scores are >= tau (spec: ask iff score >= tau)."""
    srt = np.sort(scores_neg); n = len(srt); k = int(np.floor(X * n))
    if k == 0: return float(srt[-1]) + 1e-9
    return float(srt[n - k]) + 1e-9 if srt[n - k - 1] == srt[n - k] else float(srt[n - k])

fold = {}
for s_ in singers:                      # NESTED: tau for held-out singer s_ uses only the other singers, with inner LOSO calibration
    tr = [i for i in range(len(recs)) if sg[i] != s_]; te = [i for i in range(len(recs)) if sg[i] == s_]
    rho = spearmanr(imp[tr], dF[tr]).correlation
    use_imp = bool(np.isfinite(rho) and rho >= 0.3)
    inner = loso_p(tr)
    sc_tr = np.array([evoi(inner[i], recs[i]["impact"] if use_imp else 1.0) for i in tr])
    tau = tau_from(sc_tr[neg[tr]])
    th, bh = fit_cal(tr); p_te = apply_cal(te, th, bh)
    sc_te = np.array([evoi(p, recs[i]["impact"] if use_imp else 1.0) for p, i in zip(p_te, te)])
    n_te = neg[te]; pos_te = ~n_te
    fold[s_] = dict(rho_train=None if not np.isfinite(rho) else round(float(rho), 3), use_impact=use_imp, tau=round(tau, 5),
                    n_neg=int(n_te.sum()), n_pos=int(pos_te.sum()),
                    neg_ask=int((sc_te[n_te] >= tau).sum()), pos_ask=int((sc_te[pos_te] >= tau).sum()))
use_imp_deployed = bool(np.isfinite(rho_pooled) and rho_pooled >= 0.3)
allp = loso_p(list(range(len(recs))))
sc_all = np.array([evoi(allp[i], recs[i]["impact"] if use_imp_deployed else 1.0) for i in range(len(recs))])
tau_deployed = tau_from(sc_all[neg])
dead = float(np.mean([min(allp[i], 1 - allp[i]) <= EPS for i in range(len(recs))]))
tot = lambda key: sum(f[key] for f in fold.values())
out = dict(n_windows=len(set((r["singer"]) for r in recs)) and sum(1 for _ in load_vocadito_windows()), n_candidates=len(recs),
           n_ref_negative=int(neg.sum()), n_ref_positive=int((~neg).sum()), n_cal_label_pos=int(y.sum()),
           onset_tol_s=TOL, eps_policy=EPS, X=X, spearman_pooled=round(float(rho_pooled), 3),
           use_impact_deployed=use_imp_deployed, tau_deployed=round(tau_deployed, 5),
           heldout_question_rate_on_ref_negative=round(tot("neg_ask") / max(1, tot("n_neg")), 4),
           heldout_recall_on_ref_positive=round(tot("pos_ask") / max(1, tot("n_pos")), 4),
           frac_candidates_in_dead_zone=round(dead, 4), nested_calibration=True, ask_rule="score >= tau", folds=fold)
Path(__file__).with_name("voi_dev_fit.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k != "folds"}, indent=2))
print("folds using impact:", sum(f["use_impact"] for f in fold.values()), "of", len(fold))
