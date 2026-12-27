# Component 1, version 2.3 (vocal input)

**New in 2.3 (27 December 2026):** when the recording is recognised as humming, a small Transformer (`component1/engine/note_chooser.py`, 294,000 numbers, three copies averaged) looks at all notes together and decides which semitone was meant. The rest works as in 2.0. For singing nothing changed: there it did harm in our check (53.7 to 45.6 when used on everything), so it is not used.

| Test of 2.3, run once | Untouched | 1.2.0 | 2.0 | 2.3 | Against 2.0 |
|---|---|---|---|---|---|
| **117 unused hums, 6 people left out of the models** | 48.7 | 55.0 | 63.2 | **67.9** | +4.7 [2.7, 6.9], 136 helped, 25 harmed, 6 of 6 people better |
| Practice only: 29 singers | 31.1 | 41.5 | 53.7 | 53.3 | -0.4 [-1.2, 0.0] |

**Limits of this test:** the six people were used all through development (left out of each model, but not new to the project); one data set of hums; the part that recognises humming learned from that same data set (92 of 117 found), so with other microphones it may switch on less often. The copy in this folder was then trained on all these hums, so it cannot be scored on them again. Choosing meant notes with a Transformer is known (BERT-APC): it is not our novelty.

## Version 2.0

**What is new:** after the loudness step of 1.2.0 it asks the next part's reader what it hears. A note the reader still hears differently from our own note model is held steady at its nearest semitone, and the reader is asked again. Edits that do not help are taken back. All other notes keep the person's own pitch. Page: http://127.0.0.1:8530. The 15 January demo uses 1.2.0 in `../component1`.

**Two sounds:** `accepted.wav` is for the next part only; it has short cuts that people can hear. `listen.wav` is for people: the same steadied notes, no cuts. Any page that plays the voice should play `listening_audio` from the report.

| Test against 1.2.0 | Untouched | 1.2.0 | 2.0 | Helped / harmed | Split notes |
|---|---|---|---|---|---|
| **Test, run once:** 120 hums not used in earlier method tests, 6 people new to the note model | 47.2 | 53.2 | **62.3** (+9.1 [7.5, 10.9]) | 190 / 19 | 15 to 6% |
| Practice only: 29 singers | 31.1 | 41.5 | 53.7 | 166 / 51 | 29 to 14% |

**Limits:** no test on new real users yet; singing only on practice recordings; the test hums come from one data set, and the note model may know the songs; joined notes hardly improve; the changed sound is made for the next part and people have not judged it. Holding pitch steady is known (Auto-Tune, BERT-APC); WORLD (pyworld) and Praat are tools by others. The weights still include training on NUS-48E, see `../RELEASE_LICENCES.md`.

## The page: singing, humming and reading in one place

`.\Run-Component1.ps1` opens http://127.0.0.1:8530 (`voice_page`, joined from the Tune Helper on 27 December 2026).

| The person | What happens | What they can choose to hear | `accepted.wav` for the next part |
|---|---|---|---|
| sings or hums | checked, repaired | "clearly in tune" (every sure note), "small repairs", or only cleaned | 2.0 on their own take, the same file whatever they choose |
| has a part with no clear tune | hums only that part, or all of it | the same choices | 2.0 on the joined take |
| reads words | hums the tune once | their words sung on the hum (two ways), or only the hum | 2.0 on the hum. **The sung words do not have the same timing as the hum** |
| reads and cannot hum | gets three made-up tunes, three more once | the ideas | 2.0 on the chosen idea |
| uses a recording with no clear tune anyway | told so | the cleaned recording | the recording as it is |

`recordings/<id>/voice_page_report.json`: `accepted_audio`, `listening_audio`, `same_timing`, `tune_found`, `tune_made_by_program`. A page that plays the voice should play `listening_audio`, and say so if `same_timing` is false.

**Background noise** is taken out of everything people hear, by a plain known filter (`component1/clean.py`), never out of `accepted.wav`. Good for hiss, rain and a clock (about 14 dB in our check), weak for a vacuum cleaner (4 dB). It cannot remove other voices or music.

"Clearly in tune" is for listening only: known pitch correction (WORLD) with the person's own fast movement kept, length and timing unchanged. Nobody has judged it yet, so no quality claim.

**Not ready for the public:** `voice_kind.json` and `voice_page/find.json` were trained on NUS-48E (research use only), HumTrans is CC BY-NC (no paid app), and Praat is GPL-3. New NUS-free versions were trained on open data on 27 December and did not pass their rule. `voice_page/better.py` still uses code in `../bpdr_sts/src`, so this folder does not run alone. The part finder missed its own targets (see `../tune_helper/README.md`); the page only suggests, and the person decides.

Waiting time: 29 s for a 10 s recording on the project laptop (one try, very likely on battery at a third of its speed), so up to about a minute for 20 s.

Tests: `python -m unittest discover -s tests -p "test_component1.py"`, and `python -m pytest tests/test_voice_page.py` with `TUNE_SOUNDS` (made by `tests/make_sounds.py`) and, for the browser, `TUNE_URL`.

---

The text below was written for 1.2.0.

---

# Component 1: vocal input

A person sings or hums. This component gives the next part **one sound file**, or asks the person to record again.

**What is special:** the next part (melody understanding) has a fixed note reader that we may not change. It often starts notes too early or too late. This component asks that reader what it hears, then makes the voice a little softer for less than a tenth of a second at some note changes, so the reader starts those notes at the right time. Edits that do not help are taken back. The tune, the timing, the length and the voice stay the same.

## Start the page

```powershell
.\Run-Component1.ps1
```

Recordings stay on this computer, in `recordings`, until you press Delete.

## Use it from code

```python
from component1 import prepare
r = prepare("voice.wav", "out")      # writes out/accepted.wav and out/component1_report.json
```

or `python -m component1 voice.wav out`

| `handoff_status` | Meaning | `accepted_audio` |
|---|---|---|
| `ACCEPT_PREPARED` | some note changes were softened | path |
| `ACCEPT_UNCHANGED` | the recording is handed on as it is | path |
| `RERECORD_REQUIRED` | too short, over 20 s, silent, talking, or too few notes | none |
| `TECHNICAL_FAILURE` | the file could not be read | none |

`accepted.wav` is mono, 22,050 Hz, 16 bit, and as long as the recording. Input: a WAV or FLAC file (the page also takes other formats). Only `accepted.wav` is for the next part. The notes under `private` in the report are for our own checks; notes, key, beat and chords belong to other members.

## Install on another computer

Python 3.12, then `pip install -r requirements.txt`. The melody part (`src/melody_understanding`) must be there too. It is found by itself inside the project; elsewhere set `COMPONENT1_NEXT_PART` to its `src` folder. Without it the recording is handed on unchanged, with a warning.

To connect it to the shared demo, see `integration/README.md`.

## How good is it

Score = notes the next part reads with the right start (within 50 ms) and the right pitch, 0 to 100.

| Test | Without | With | Result |
|---|---|---|---|
| Humming, 59 recordings, 2 new people | 45.2 | 54.8 | passed |
| Singing, 103 recordings, 19 trained singers | 28.5 | 30.9 | **not passed** (the goal was +5) |

- These tests were made with versions 1.1 and 1.0. In that humming test 45 of all 94 hums were taken for singing and left unchanged. Version 1.2 treats humming and singing the same way, so this cannot happen. That change was checked on practice recordings only, not on new people.
- On practice hums, simply softening every note start did as well as asking the reader. On practice singing, asking the reader was clearly better.
- It does not repair wrong pitch.
- A better note model would hardly help: with perfect notes the practice score goes from 54.4 to 55.2 (humming) and from 41.7 to 43.5 (singers new to the model). The fixed reader is the limit. A longer search gained about 3 points but failed its harm rule, so it is not used.
- The +9.6 for humming counts the two people the same. Counted by recording it is about +6.8.
- The same note reader with a window half as long scores 58.9 on that humming test without our help. This component is for a reader that cannot be changed.
- Whether people can hear the change has not been tested yet.
- All results are for this one note reader.

**Checks of version 1.2 on practice recordings** (12 hums, 6 singers; these recordings were used while building, so they do not show how it does on new people):

| Condition | Change in score | | Condition | Change in score |
|---|---|---|---|---|
| clean | +10.9 | | too loud | +9.3 |
| vacuum cleaner | +11.5 | | telephone | +9.4 |
| rain | +15.1 | | echo | +8.4 |
| clock | +9.0 | | only 5 seconds | +8.3 |
| quiet | +10.7 | | | |

No crash and no wrong length in 162 runs. One recording takes 5 to 15 seconds on the project laptop, longer when it is busy.

## Folder

`component1/handover.py` is the method. `component1/engine` holds copied research modules and the three trained note finders; `origin.json` says where each came from. Rebuild it with `bpdr_sts/tools/build_component1_engine.py`.
