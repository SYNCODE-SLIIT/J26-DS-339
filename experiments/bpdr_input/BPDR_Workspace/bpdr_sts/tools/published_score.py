"""The note score as in the published eval.py of Dynamic HumTrans (mir_eval precision_recall_f1_overlap with onset_tolerance .05, pitch_tolerance 1 cent, offset_ratio None),
written again without mir_eval: best one-to-one matching, start difference rounded to 0.1 ms and at most 50 ms, same whole semitone, end not used.
exact = same octave as the score; any octave = the WHOLE recording may be moved by octaves (not each note alone)."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

def score(T, on, midi):
    """T: notes x (start, end, midi). Our notes: starts and whole midi numbers. Returns (exact, any octave) F1."""
    if len(on) == 0 or len(T) == 0: return 0., 0.
    near = np.round(np.abs(T[:, 0][:, None] - np.asarray(on)[None]), 4) <= .05; d = T[:, 2][:, None] - np.asarray(midi, float)[None]
    g = [2 * int((maximum_bipartite_matching(csr_matrix(near & (np.abs(d + 12 * o) < .01)), perm_type="column") >= 0).sum()) / (len(T) + len(on)) for o in range(-6, 7)]; return g[6], max(g)
