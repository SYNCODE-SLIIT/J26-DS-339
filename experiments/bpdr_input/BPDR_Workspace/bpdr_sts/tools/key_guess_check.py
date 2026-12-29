"""How often is the key guessed from real humming the one the intended tune implies? Uses saved pitch tracks of already-opened HumTrans people.
The intended key is itself estimated from the written notes (no key labels exist). The chord planner works in the relative major, so that is what is compared.
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
from note_repair_eval import H, f0_of, ref_notes, true_key
from bpdr_sts.note_repair import plan_note_repair
rel = lambda k, md: (k + (3 if md == "minor" else 0)) % 12
rows = []
for p in sorted(glob.glob(str(H / "analysis/*.ref.npz"))):
    k = os.path.basename(p)[:-8]
    if k[:3] not in ("F01", "F02", "F03", "F04", "F05", "M01", "M02") or not (R / f"results/note_repair/f0_cache/{k}.npz").is_file(): continue
    n, _ = ref_notes(k)
    if len(n) < 8: continue
    t, f, v, e = f0_of(k); g = plan_note_repair(t, f, v, e)
    if g["key_pc"] is None: continue
    # The singer may hum in any transposition; the written notes were already moved to the sung octave/offset, so remove the sung offset first.
    c = 1200 * np.log2(np.where(v, f, 440.) / 440.); off = np.nanmedian([np.median(c[(t >= a) & (t < b) & v]) - r if ((t >= a) & (t < b) & v).sum() > 2 else np.nan for a, b, r in n])
    tk = true_key([(a, b, r + 100 * round(off / 100)) for a, b, r in n])
    rows.append((k[:3], (rel(g["key_pc"], g["key_mode"]) - rel(*tk)) % 12, float(g["key_probability"]), len(n), float(off)))
d = np.array([r[1] for r in rows]); ppl = sorted({r[0] for r in rows})
hi = np.array([r[2] for r in rows]) >= .8
out = dict(schema="key_guess_check/0.1", clips=len(rows), people=len(ppl), right=round(float((d == 0).mean()), 3), per_person={p: [round(float(np.mean([r[1] == 0 for r in rows if r[0] == p])), 3), sum(r[0] == p for r in rows)] for p in ppl},
    off_by_fourth_or_fifth=round(float(np.isin(d, (5, 7)).mean()), 3), when_confident_ge_0_8=dict(clips=int(hi.sum()), right=round(float((d[hi] == 0).mean()), 3)), when_not_confident=dict(clips=int((~hi).sum()), right=round(float((d[~hi] == 0).mean()), 3)),
    median_abs_sung_offset_cents=round(float(np.median([abs(r[4]) for r in rows])), 1), note="Intended key estimated from written notes, not labelled. Short clips, development and M02 evaluation people, all already opened.")
(R / "results/input_sensitivity/key_guess.json").write_text(json.dumps(out, indent=1), "utf-8"); print(json.dumps(out, indent=1))
