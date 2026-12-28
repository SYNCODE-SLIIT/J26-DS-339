"""Writes and executes the three notebooks. Usage: python make_notebooks.py 01 02 03"""
import sys

import nbformat
from nbclient import NotebookClient

M, K = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
SETUP = "%matplotlib inline\nimport collections, json\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
NB = {}
NB["01"] = ("01_data_and_cleaning.ipynb", [
    M("# Phase 5a-1: data audit and cleaning\nUses the frozen song list in `snapshot_ids.json`. Source tracks are only read."),
    K(SETUP + "from p5a.sources import freeze, load_hooktheory, load_old\nfrom p5a.audit import chord_check, key_accuracy\nfrom p5a.build import build\nfrom p5a.keys import KeyModel\nfrom p5a.dataset import Corpus\nfrom p5a.config import chord_name\nnew, hook, old = freeze(), load_hooktheory(), load_old()\nprint(len(new), 'new songs |', len(hook), 'Hooktheory sections |', len(old), 'old windows (its test split stays locked)')"),
    M("## Quality tags"),
    K("tags = collections.Counter(t for s in new for t in s['tags'])\npd.Series(tags).sort_values(ascending=False).to_frame('songs').assign(share=lambda d: (d.songs / len(new)).round(3))"),
    M("## Are the automatic chords right?\nSongs that also have human Hooktheory annotations are aligned over all offsets and half/double tempo. The control aligns the same annotations to random songs."),
    K("real, control = chord_check(new, hook)\npd.DataFrame({n: dict(pairs=len(x), median_root=np.median([r['root'] for r in x]), mean_root=np.mean([r['root'] for r in x]), mean_exact=np.mean([r['exact'] for r in x])) for n, x in (('same song', real), ('random song', control))}).T.round(3)"),
    M("## Key estimation\nFitted on human keys, tested on other human-labelled sections. A solo singer only provides the last row."),
    K("km = KeyModel([h for h in hook if h['split'] == 'TRAIN'])\nV = [h for h in hook if h['split'] == 'VALID']\npd.DataFrame({n: dict(accuracy=key_accuracy(km, V, **k)[0]) for n, k in {'chords + melody': {}, 'chords only': dict(use_melody=False), 'melody only': dict(use_chords=False)}.items()}).T.round(3)"),
    M("## Do the melodies fit the chords?\nShare of sung time on a chord tone, by quality tag and by dataset."),
    K("D = build()\nfit = lambda P: sum(p['fit'].sum() for p in P) / sum(p['cov'][p['y'] >= 0].sum() for p in P)\ntr = D['vocal']['train']\nrows = {'new: ' + t: [p for p in tr if t in p['tags']] for t in ('clean_vocal', 'likely_rap_or_speech', 'rough_or_fragmented_vocals', 'low_vocal_or_instrumental')}\nrows |= {'new: all': tr, 'old: training windows': D['old']['train'], 'human annotations': D['hook']['train']}\npd.DataFrame({k: dict(chord_tone_share=fit(v), items=len(v)) for k, v in rows.items()}).T.round(3)"),
    M("The old windows had already been filtered in Phase 3, so they are not directly comparable with *all* new songs."),
    M("## Cleaning levels and splits\nSplits are by artist. Cleaning affects training windows only; every model is scored on the same validation beats."),
    K("print({k: len(v) for k, v in D['vocal'].items()}, 'songs per split')\nlv = {}\nfor l in ('loose', 'medium', 'strict'):\n    c = Corpus(tr, level=l, device='cpu'); lv[l] = dict(windows=len(c), songs=len(set(c.sid.tolist())))\npd.DataFrame(lv).T"),
    M("## Most common chords (relative-major frame)"),
    K("y = np.concatenate([p['y'][p['eval']] for p in tr]); c = np.bincount(y, minlength=84) / len(y)\npd.Series({chord_name(i): c[i] for i in np.argsort(-c)[:15]}).round(3).to_frame('share of beats')"),
])
NB["02"] = ("02_experiments.ipynb", [
    M("# Phase 5a-2: model experiments (validation)\nEach run is one entry in `p5a/experiments.py`. The cell below trains only runs that have no saved result, so it is safe to rerun. Intervals are 95% song-resampled differences; they do not include seed variation."),
    K(SETUP + "from p5a.report import *\nfrom p5a.experiments import C\nR = runs()\nmissing = [n for n in C if n not in R]\nprint('missing runs:', missing)\n# To train them: !{sys.executable} -m p5a.experiments <names>"),
    M("## Baselines"),
    K("from p5a.build import build\nfrom p5a.baselines import HMM, Majority\nfrom p5a.train import score\nD = build(); val = [p for p in D['vocal']['val'] if p['eval'].any()]\nB = {}\nfor n, m in {'majority': Majority(), 'HMM, no melody': HMM(use_melody=False), 'HMM': HMM(0.5)}.items():\n    m.fit(D['vocal']['train']); B[n] = score([m.predict(p) for p in val], val)[0]\npd.DataFrame(B).T[METRICS].astype(float).round(3)"),
    M("## A. Old or new data?\nSame model and training code. Rows: training data. Columns: validation songs. Three seeds, mean accuracy."),
    K("pd.DataFrame({'new songs': {'new': seeds(['base'])['mean'].iloc[0], 'old': seeds(['A_old'])['mean'].iloc[0]}, 'old songs': {'new': seeds(['base'], get=lambda j: j['extra']['old'])['mean'].iloc[0], 'old': seeds(['A_old'], get=lambda j: j)['mean'].iloc[0]}, 'human annotations': {'new': seeds(['base'], get=lambda j: j['extra']['hook'])['mean'].iloc[0], 'old': seeds(['A_old'], get=lambda j: j['extra']['hook'])['mean'].iloc[0]}}).round(3)"),
    M("## B-D. Cleaning, context, melody source"),
    K("table(['base', 'B_loose', 'B_strict', 'C_8bar', 'C_32bar', 'D_fill'])"),
    M("## E. Architecture and loss"),
    K("table(['base', 'E_perbeat', 'E_small', 'E_note_plain', 'E_note_temporal', 'E_crf', 'E_classweight', 'E_masked'])"),
    M("## F, J, R. Pretraining, extra data, regularisation"),
    K("table(['E_masked', 'R_masked_small', 'R_masked_drop', 'R_masked_loose', 'R_masked_fill', 'F_pre', 'F_ft', 'F_ft_crf', 'F_ft_masked', 'J_old', 'J_hook', 'J_all', 'J_ft'], ref='E_masked')"),
    M("## G. Genre\nCompare each genre model with its twin without genre."),
    K("display(table(['base', 'G_add', 'G_film'])); display(table(['F_ft', 'G_ft_film'], ref='F_ft')); display(table(['E_masked', 'R_masked_genre'], ref='E_masked'))"),
    M("## H. Would more songs help?"),
    K("s = seeds(['H_25', 'H_50', 'base']); s.index = ['25%', '50%', '100%']; s.round(3)"),
    M("## Does the model listen to the melody?\nAccuracy with the right melody, with another window's melody, and with the key estimated from melody alone."),
    K("names = ['base', 'E_masked', 'F_ft_masked', 'J_all']\npd.DataFrame({n: dict(normal=on_new(R[n])['result']['acc'], shuffled=R[n]['extra']['shuffled']['result']['acc'], melody_only_key=R[n]['extra']['melkey']['result']['acc']) for n in names}).T.round(3)"),
    M("## Three-seed comparison"),
    K("s = seeds(['A_old', 'base', 'E_note_temporal', 'E_masked', 'F_ft_masked', 'J_all', 'J_ft']); display(s.round(4))\nbars(s['mean'].to_dict(), 'New-data validation accuracy, mean of 3 seeds (line: seed range)', 'validation_seeds', ref=('HMM baseline', B['HMM']['acc']), errors=s[['low', 'high']].values);"),
])
NB["03"] = ("03_final_test.ipynb", [
    M("# Phase 5a-3: final test\nThe rules were written in `README.md` before scoring. `python -m p5a.final` ran once and refuses to run again; this notebook reads its saved output."),
    K(SETUP + "from p5a.report import *\nfrom p5a.config import chord_name\nT = json.loads((RUNS / 'TEST.json').read_text()); best = T['finalist']\nprint('Finalist:', best, '| validation means:', {k: round(v, 4) for k, v in T['val'].items()})\npd.DataFrame(T['results']).T[METRICS].astype(float).round(3)"),
    M("## Paired differences\n95% song-resampled intervals, pooled over three seeds."),
    K("pd.DataFrame(T['ci'], index=['low', 'high']).T.round(3)"),
    K("r = T['results']; g = lambda n: [r[x]['acc'] for x in (n, f'{n}@s1', f'{n}@s2')]\nV = {'Most common chord': [r['majority']['acc']], 'HMM': [r['hmm']['acc']], 'Transformer, old data': g('A_old'), 'Transformer, new data': g('base'), '+ masked training': g('E_masked'), f'Finalist ({best})': g(best), 'Finalist, 3-model average': [r['ensemble']['acc']]}\nbars({k: np.mean(v) for k, v in V.items()}, 'Test accuracy (line: seed range)', 'test', errors=[(min(v), max(v)) for v in V.values()]);"),
    M("## By genre (finalist, seed 0)\nFew songs per genre, so treat differences as rough."),
    K("pd.DataFrame(T['genre']).T.sort_values('acc', ascending=False).round(3)"),
    M("## Example predictions\nThree test songs picked at random. One label per beat, bars separated by `|`."),
    K("from p5a.build import build\nP = np.load(RUNS / 'test_predictions.npz'); S = [p for p in build()['vocal']['test'] if p['id'] in P.files]\nfor i in np.random.default_rng(5).choice(len(S), 3, replace=False):\n    s = S[i]; p = P[s['id']]; m = np.flatnonzero(s['eval'] & (s['pos'] == 0)); a = m[len(m) // 3]\n    row = lambda v: ' '.join(('| ' if s['pos'][t] == 0 else '') + (chord_name(v[t]) if v[t] >= 0 else 'n/a').ljust(9) for t in range(a, min(a + 32, len(p))))\n    e = s['eval']; print(s['artist'], '-', s['title'], f\"({s['primary']}), accuracy {np.mean(p[e] == s['y'][e]):.2f}\"); print('true ', row(s['y'])); print('model', row(p), '\\n')"),
])
for k in sys.argv[1:]:
    f, cells = NB[k]
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": "."}}).execute()
    nbformat.write(nb, f)
    print("wrote", f)
