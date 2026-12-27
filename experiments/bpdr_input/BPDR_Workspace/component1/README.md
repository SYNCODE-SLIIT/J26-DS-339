# Component 1: vocal input

A person sings or hums. This component gives the next part **one sound file**, or asks the person to record again.

**What is special:** the next part (melody understanding) has a fixed note reader that we may not change. It often starts notes too early or too late. This component asks that reader what it hears, then makes the voice a little softer for less than a tenth of a second at some note changes, so the reader starts those notes at the right time. Edits that do not help are taken back. The tune, the timing, the length and the voice stay the same.

## Start the page

```powershell
.\Run-Component1.ps1
```

It opens http://127.0.0.1:8527. Record or choose a file, hear the result, save it. Recordings stay on this computer, in `recordings`, until you press Delete.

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

## Test

`python -m unittest discover -s tests`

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
