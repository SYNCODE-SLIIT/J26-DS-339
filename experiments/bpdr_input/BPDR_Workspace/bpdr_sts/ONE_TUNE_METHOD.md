# One Tune: one model for all ways to give a tune

Started 2026-12-22. Status: first training runs. Not in the app yet.

## What it does

| The user gives | Clue type | What the model does |
|---|---|---|
| Words + humming | HUM | Finds the tune the person most likely meant, and up to 3 versions |
| Words + ready tune | EXACT | Keeps the tune; finds beat and key |
| Words only | NONE | Writes a plausible tune. It cannot know the tune in the person's head |

The model works on notes, not on sound. The existing code finds the notes, matches the words to them and sings with the user's own voice.

## Model

A Transformer with about 0.8 million parameters. One slot for each hummed note, tune note or spoken syllable.

- Timing stream: length, gap, pause.
- Pitch stream: what was hummed.
- The two are encoded apart and then joined. This is the BPDR idea.
- Output for each slot, in order: keep, join or drop; the note; length to the next note on a quarter-beat grid; plus key and place in the bar.

## Data

HumTrans, official training songs, tunes from allowed singers' files only (licence CC-BY-NC: research use, not commercial).

| Part | Songs | Use |
|---|---|---|
| Train | 305 (595 tunes, 16,241 notes, 210 real hums) | Learning |
| Dev | 45 (88 tunes) | Choosing |
| Test | 100, singer M02 | One run, after a written declaration |

M02 was used once before, for note repair, so it is a new singer and new songs for this model but not a never-seen test set for the project.
Not used: singers M03-M05, the official VALID and TEST songs, and `Hooktheory_Test_MIDI` (the team's test set).
Bad humming is made by computer. The training mistakes and the test mistakes come from two different programs, but both are simulations.

## Version 2: more data, and it starts from today's rules (22 December)

| Source | Songs | Pieces | Notes | Licence |
|---|---|---|---|---|
| HumTrans training songs | 302 | 589 | 16,052 | CC-BY-NC 4.0 |
| POP909, commit 0992bb6 | 820 | 8,177 | 240,466 | MIT |
| Nottingham, commit d83e6ed | 995 | 4,850 | 166,385 | GPL-3.0 |

- **Copies removed:** a song is left out when 12 melody steps in a row match a dev or test song (18 songs, and 3 HumTrans songs). A piece is left out when 8 match (1,953 pieces are missing for one of these two reasons). The check does not depend on key or speed. The sealed HumTrans VALID and TEST tunes were not opened, so the same check must be run before they are used.
- **The rule method's opinion is an input:** its note, how sure it is, and its key. The model learns when to follow it and when to change it.
- **Key labels:** POP909 gives one key for a whole song. For the other sets the key is worked out from the notes, so key scores there are against an estimate.

## Why key and beat count too

Component 1 must give the next parts useful, trustworthy information. In our own test a wrong key changed the chords most, then wrong notes, then tempo and first beat. So the comparison also reports: key exactly right, same scale (what the chord planner needs), and note lengths right on the grid.

## Results on the dev songs (22 December): the model is not better than the rules

45 dev songs, 87 clips, one training run each. "Bad" humming is simulated. Notes right, %:

| Humming | Rules (`song`) | v1 HumTrans only | v2 more data + rule opinion | v3 consistent answers + more good hums |
|---|---|---|---|---|
| as recorded | 95.5 | 62.9 | 89.7 | 92.1 |
| mild | 76.2 | 54.5 | 66.7 | 69.2 |
| bad | 48.7 | 43.4 | 46.1 | 46.3 |
| half read | 39.9 | 38.3 | 33.8 | 37.5 |

The rule for app use was set before the results. No version passes it, so the app still uses the rules.

**Second idea, also not shown to help: the model finds the key, the rules find the notes.** (`tools/check_key_then_rules.py`)
- Notes against the rules alone: +0.3 points [-1.3, 1.8].
- Key exactly right: rules 28.0%, model 35.6%, +7.6 [2.5, 12.6], over all five conditions. But the true key is an estimate made by `tune_key`, which also labelled training data. Running the same estimator on the rules' own notes gives 33.3%; the model is +2.3 over that [-3.6, 8.4]. So a real advantage is not shown.
- On bad humming the key is right only about 17% of the time with either method.

**"Best of 3 versions" is a weak measure. Do not use it to claim a gain.** Replacing `clean` raises it by 1.5 points with the model's key, 2.3 with the rules' next key, and 2.8 with a random key. It rewards any different version. The earlier v1 and v2 gains on this measure can have the same cause. A useful test needs people choosing by ear.

The first form of this check had a mistake (its "second key" was almost random). It was corrected before these numbers.

**Effect on chords:** no shown gain either; see `CHORD_TEST.md`. Training is stopped (user decision, 22 December).

**One model for everything is not reached.** Speech without a tune: about 36% of practice notes right in v2. Ready tunes are only copied.

Not done: other seeds, split against mixed, the one-time M02 test. No reason to use M02 for a model that loses on dev.

## Improvement plan for Component 1

1. One model gives notes, key and beat together, better than the rules. *(training now)*
2. It says how sure it is about each note and the key. Check that 80% sure means right 8 times in 10.
3. The app marks unsure notes, so the user fixes only those.
4. Send its key, beat and notes to Pasan's and Rahul's models and measure the change in chords, not only in notes.
5. Real untrained singers, after ethics approval. All bad humming so far is simulated.

## Rule for using it in the app (set before any result was seen)

It replaces today's rules in hum mode only if, on the dev songs, its main answer beats the best rule (`song`) on `bad` and `half_read` humming and loses no more than 1 point on `as_recorded`.

## BPDR test

`split` keeps timing and pitch apart; `mixed` has the same size with one stream. A real answer needs at least 3 seeds each. An earlier test of the older model found no difference.

## Commands (from `bpdr_sts`, with `PYTHONPATH=src`)

- Make the big training set: `python tools/make_tune_pool.py pool_v2`
- Train: `python tools/train_one_tune.py NAME --pool pool_v2 --streams split --seed 0 --steps 7000`
- Compare on dev songs: `python tools/check_one_tune.py dev NAME`
- Tests: `python tests/test_one_tune.py`
