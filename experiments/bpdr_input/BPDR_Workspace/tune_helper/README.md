# Tune Helper (trial version, in the 15 January demo only if it sounds good on 8 January)

For people whose singing is partly like talking. It looks for parts where no clear tune is heard, asks for a short hum of only that part, puts the hum in, and gives one `accepted.wav` through Component 1 1.2.0 (unchanged). No song name and no musical words are needed.

Start: `powershell -ExecutionPolicy Bypass -File Run-TuneHelper.ps1`, then http://127.0.0.1:8528

At the end the person picks between versions made from their own voice (`better.py`): read words sung on the tune they hummed, or their singing with steadier notes and timing. The plain recording is always one of the choices.

**Two files after read words:** `voice.wav` = the sung words, for listening. `accepted.wav` = the hum itself through Component 1, for the next part, because the sung words lose the hummed rhythm (right note at the right time: 58.5 for the hum, 30.0 for "extra clear", 46.8 for "more like a song"). Harmonies made from the hum will not lie exactly under the sung words.

**"I can't hum it, give me ideas":** three new tunes for read words, three more once. Made by simple rules (`IDEAS_BY` in `app.py`); the trained model in `ideas.py` waits for a listening test. They are new tunes, not the one the person had in mind.

## What was measured (details in `../PLAN.md`, TUNE HELPER)
| Test | Result | Rule | |
|---|---|---|---|
| Spoken parts found (12 people, really read words between real singing) | 80% [69, 88] | 90% | not passed |
| Real singing asked about, by mistake (118 new recordings, MTG-QBH) | 14.4% | at most 10% | not passed |
| Right second takes accepted (40 joins, 20 other pairs of the same 12 singers; 16 are the reverse of a pair used to choose the limit) | 62% | 70% | not passed |
| of those: right height / right start | 100% / 84% | 90% / 80% | passed |
| Takes from the wrong place accepted | 11% of 36 | at most 10% | not passed |
| Words of "extra clear" found by a speech program (12 new people) | 94% (82% before) with the old syllable finder; the present open one has 88.9% on 10 other sentences (old one 86.3%) | at least 10 points more | passed with the old one |

Not tested: half-sung voices, hums as the second take, and whether a hum of one part is better than humming the whole tune again.
Between .45 and .7 the page says it is not sure and the person decides; the table is for .45.
Limits: the words in a replaced part are lost (not when the whole tune is hummed); the length may change; a part in the first second needs a whole hum. So the page only suggests; the person listens and decides.

## Known work
Putting a hum into a sung take (VocaRefiner, 2013), marking weak parts against a known song, and recording a part again are not new. In our searches we did not find a system that finds the parts without a known song and asks for a hum of only those.

## Files
`tune_helper/find.py` finder (logistic model, 15 numbers, 1 s windows), `join.py` place, height and joining, `app.py` server, `page.html`, `tests/`. Every try is logged in `recordings/<id>/state.json` until it is deleted on the page. Finder trained on NUS-48E (research use only). Needs Parselmouth (GPL-3).
