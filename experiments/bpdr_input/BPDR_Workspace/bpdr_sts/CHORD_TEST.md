# Does Component 1's output lead to the right chords? (22 December 2026)

Uses only our own chord picker (`hum_tune.pick_chords`). No teammate's code was run or changed. 45 dev songs, 87 clips, five humming conditions; all except "good" are simulated. Command: `python tools/check_chords.py dev v3_split_s0`.

**Score:** % of the time with the same chord as the picker gives for the true tune in its true key and beat. The true tune scores 100. Many hums cover only part of the tune, so about 87 is the most a hum can reach.

| Humming | Rules (in the app) | Simple key step | One Tune key | Random key | True key | True notes | True beat | True key + beat | All true |
|---|---|---|---|---|---|---|---|---|---|
| Good (real) | 48.8 | 51.2 | 49.7 | 9.3 | 56.7 | 48.1 | 74.2 | 87.7 | 87.5 |
| Slightly bad | 28.3 | 29.0 | 29.2 | 8.3 | 49.7 | 37.0 | 35.5 | 67.8 | 88.2 |
| Bad | 8.6 | 8.4 | 7.8 | 5.1 | 34.2 | 15.7 | 10.2 | 45.0 | 87.1 |
| Very bad | 5.7 | 6.7 | 7.0 | 5.2 | 35.4 | 13.9 | 7.2 | 35.7 | 85.3 |
| Half read, half sung | 7.5 | 7.3 | 8.0 | 5.6 | 36.2 | 13.2 | 7.7 | 42.0 | 86.6 |
| All | 19.8 | 20.5 | 20.3 | 6.7 | 42.4 | 25.6 | 27.0 | 55.6 | 87.0 |

## What it shows
- **Where the key comes from hardly matters among the three methods.** Over all conditions against the rules: simple step +0.7 [-0.1, 1.6], One Tune +0.6 [-0.9, 2.0]. Neither is shown to be better.
- **Knowing the true key** gives +22.6 [19.7, 25.7] over all conditions. It is the biggest single gain for every simulated bad condition.
- **Knowing the true beat** gives +25.3 [18.5, 31.6] on good humming, where it is the biggest single gain.
- **Knowing both**, with the rules' own notes: +35.8 [31.6, 40.4] over all, +38.9 [31.7, 46.7] on good humming.
- On good humming the speed is right in 66 of 87 clips, and the bar also starts in the right place in 36 of those.

## Limits
- The target is our picker's own answer, not chords written by a musician. The true key is an estimate from the notes.
- "True" values are the most that could be gained. People may not follow a starting chord or a click exactly.
- The first run had a fault (a note slightly before a beat was not counted as on it). It was found because "all true" scored too low, and fixed; the numbers here are from after the fix.
- Dev songs only. The M02 test was not used.

## Built from this result: a starting chord and a count (22 December 2026)

Hum step in the app, on by default. The page plays a chord, then four clicks; the chord and clicks are cut from the recording. `read_hum(..., guide=...)` uses the known key and beat, but goes back to guessing when the hum fits another key or beat much better (`KEY_DOUBT` 6.0, `BEAT_DOUBT` 0.2, chosen on 42 training clips).

Same score as above, 87 dev clips (`python tools/check_guide.py dev`):

| Humming | Guessing only | Follows both | Chord only | Click only | Follows neither |
|---|---|---|---|---|---|
| Good (real) | 48.8 | 71.7 | 57.8 | 57.7 | 47.4 |
| Slightly bad | 28.3 | 53.4 | 39.5 | 23.5 | 17.5 |
| Bad | 8.6 | 33.2 | 28.8 | 8.5 | 8.3 |
| Half read, half sung | 7.5 | 32.5 | 29.5 | 6.0 | 5.9 |
| All | 23.3 | 47.7 | 38.9 | 23.9 | 19.8 |

Against guessing, all conditions: follows both +24.4 [20.6, 27.9]; follows neither -3.5 [-5.6, -1.8]. So it costs a little when people ignore it, and most for slightly bad humming (-10.7 [-15.8, -6.0]).

**Limits:** nobody has hummed to our chord and click yet. Real hums were used with made-up guides: a follower gets the hum's own key and beat with a small delay and speed error. How many people really follow is not known. The app's "was it followed?" answer is weak: with a wrong chord it still said "followed" 41% of the time.
