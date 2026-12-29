# Component 1 design: make the user's voice useful to the rest of the system

**DRAFT, 22 December 2026.** For the owner, Vishwa, Pasan and the supervisor to agree. The parts marked "new" were built later the same day, inside Component 1 only. **Section 10 says what was built and what the test showed; where it differs from sections 4 to 8, section 10 is right.**

## 1. Purpose

> Turn any raw vocal recording into input that the next components can use, tell them how sure we are, and say honestly when a recording cannot be used.

Helping people who cannot sing well is **one case** of this, not the whole purpose.

## 2. How the whole system fits together

| Part | Owner | Needs | Gives |
|---|---|---|---|
| **1. Vocal input (this design)** | Praveen | The user's voice | Checked audio, status, and information about it |
| 2. Melody understanding | Vishwa | Checked audio | Notes. Key, tempo, beats and phrases are planned, but are empty today |
| 3. Chord planning | Pasan | Notes, key, beat grid, metre, exactly 16 bars | A basic chord for each beat |
| 4. Chord refinement | Rahul | The same, plus basic chords and genre | Detailed chords |

`system.md` uses the name "Component 1" for Vishwa's part. The signed proposals and the team README give the vocal input part to Praveen. This design follows the signed proposals.

**Gaps found by reading the code**
1. **Nobody gets key, tempo or beats from the user's voice.** The team demo reads them from saved files.
2. **The team demo cannot take a new recording.** It only plays library songs. Its newest version uses live notes, but only inside the saved song.
3. **The lengths do not match.** Chord planning stops unless there are exactly 16 bars, which is 32 seconds at 120 BPM. Vocal input allows at most 20 seconds.
4. **Cleaner audio alone did not help.** Prepared audio changed the note score of the shared note finder by +0.000 (redesign brief, section 0). The useful thing to pass on is information, not only a cleaner file.

## 3. What the next parts are most sensitive to (measured today)

The team's real saved chord models were run on 92 clean melodies, mostly with a clear major key. Minor and unusual tunes are largely untested. One thing was damaged at a time. The score is how much of the time the chords stayed the same as with the clean input.

| Damage | Planner: chords unchanged [95%] | Simple rule harmoniser |
|---|---|---|
| Key one semitone wrong | 2% [1, 3] | 0% |
| **Key C, 120 BPM and a wrong first beat (nothing known)** | **18% [13, 24]** | 17% |
| Relative minor taken as major | 24% [19, 29] | 0% |
| Key wrong by a fourth or a fifth | 29% [25, 34] and 30% [25, 34] | 42% and 38% |
| 25% of notes one semitone wrong | 46% [41, 51] | 74% |
| 25% of notes joined to the note before | 68% [64, 71] | 77% |
| Only 8 of 16 bars | 67% [62, 73] | 100% |
| 25% of notes an octave wrong | 69% [65, 73] | 100% |
| 25% of notes split in two | 79% [76, 81] | 100% |
| Key correct, but 120 BPM and a wrong first beat | 80% [77, 82] | 66% |
| First beat one beat late | 90% [88, 91] | 65% |
| Small timing errors (50 ms) | 98% [98, 99] | 90% |
| *For comparison: a different song's melody* | *18% [14, 21]* | *26%* |

**Reading it**
- **The key matters most.** If the contract's default values (key C, 120 BPM) were used, the chords would be about as far off as if we sent a different song. The team demo does not do this today; it uses saved keys and beats. But a new recording has no saved key.
- **Note boundaries matter too.** Joining a quarter of the notes changes about a third of the chords. This is a reason to keep the note-boundary work, not proof that it helps: joining notes also loses a pitch, and it scores about the same as losing 25% of the notes (65%). An earlier test with 14 singers found no proven chord gain from better notes.
- **Tempo and first beat** matter less to the planner, but clearly to the simple rule.

**How good is our key guess?** (This is the older method from note repair, on humming. The main app uses a newer one, see section 10.) On 633 humming clips from 7 people it agreed with the key of the written tune **72%** of the time. When the method was at least 80% sure, it agreed 92% of the time (245 clips). When it was less sure, 60% (388 clips). So its confidence looks useful for deciding when to ask. **Two warnings:** six of the 7 people helped develop the method, and the only evaluation singer (M02) scored just **49%**. Also, the "right" key is itself an estimate made with the same key profiles, not a human label.

**Limits of these tests**
- They measure **change, not quality**. The melody files have no chord labels.
- Beats and keys were fitted by a program, and only 92 of 1,479 files fitted well enough.
- A wrong key hurts partly by design, because the planner names chords relative to the key.
- The planner is itself weak: about 31% exact chords in its owner's validation. A better planner may react differently.
- All of this is exploratory, not a final test.

Files: `bpdr_sts/tools/input_sensitivity_pilot.py`, `bpdr_sts/tools/input_sensitivity_supplement.py`, `bpdr_sts/tools/key_guess_check.py`, `bpdr_sts/results/input_sensitivity/`.

## 4. The design: capture, check, guess, ask, pass on

1. **Capture (new).** Before recording, the user picks a genre and a speed. The app plays the home chord and a count-in. A single starting note is not enough, because it could be any note of the key. This gives tempo, metre, first beat and a likely key **without asking for note names**, which the proposal forbids (FR4). Singers may ignore the chord, so the app compares the captured key with the guessed one and asks when they disagree. Free recording and file upload stay possible.
2. **Check (exists).** Refuse broken, silent or clipped audio with a clear reason. Two voices at once are still wrongly accepted in 7 of 8 tests, so this must be fixed or stated.
3. **Guess with a confidence (partly exists).** Estimate key and pitch, and mark likely note boundaries. Every value carries how sure we are.
4. **Ask only when unsure (partly exists).** The app already asks about notes. The new question is about the key: play the tune with two possible home notes and ask which sounds finished. Ask first about what changes the chords most.
5. **Prepare only when it helps (exists, rules new).** See section 5.
6. **Pass on (extend).** Give the next parts one package.

### The package (new version of the existing hand-off file)

| Field | Notes |
|---|---|
| `status`, `accepted_audio` | As in the proposal. No audio when refused |
| `tempo_bpm`, `metre`, `first_beat_s` | New |
| `tonic_pc`, `mode` | New. Both possible keys when unsure |
| `genre` | New. Chosen by the user |
| `bars_available` | New. So the planner knows how much music there is |
| `pitch_track`, `boundary_hints`, `user_answers` | Exist |
| `as_sung`, `repaired` | Always kept apart |

Each new value carries `source` (`captured`, `user`, `estimated` or `unknown`) and `confidence`. **An unknown value is never silently replaced by C major or 120 BPM.** Vishwa still owns the final notes, key and beats. These are inputs to that work, not a replacement for it.

### The 16-bar problem (needs Pasan's agreement)
At 96 BPM or faster, 8 bars fit in 20 seconds. Repeating an 8-bar take to fill 16 bars kept 71% [66, 76] of the chords, and sending only 8 bars kept 67% [62, 73]. Neither is clearly better. **Proposal:** record 8 bars and repeat them, because this needs no change to the planner. Slower than 96 BPM, 8 bars do not fit: then record 4 bars and repeat them (67% [61, 72] kept), or raise the time limit if Pasan and the supervisor agree.

## 5. What happens to each kind of input

| Input | Action | Evidence today |
|---|---|---|
| Good singing | Pass on unchanged | Repair broke 9 to 10% of right notes in good sung words |
| Humming, off-key | Offer note repair, user decides | +3.9 points with the key known; not proven with the key guessed |
| Off-key singing with words | Pass on unchanged, ask about key and unclear notes | No gain from repair yet |
| Half-read or speech | Say that no clear tune was found, ask to hum it | Speech models did not find real tunes |
| Noisy, clipped or silent | Clean lightly or ask to record again, with the reason | 0 of 96 good recordings refused |
| Several singers | Should be refused | **Open problem** |

## 6. Research questions

| | Question | Main measure | Counts as a yes if | Otherwise |
|---|---|---|---|---|
| **RQ1** | Which input mistakes damage the chords most? | Chords unchanged against clean input, by song, then agreement with real chord labels | The order of damage holds on a second, labelled set and with two harmonisers | Report it as specific to one model |
| **RQ2a** | Does asking only when unsure give the chord step better input than guessing alone? | Chord agreement with the reference input, by singer | The 95% interval of (guess and ask) minus (guess only) is above zero, with at most one extra question on average | Report no benefit found |
| **RQ2b** | Does capturing the key and beat while recording help further? | The same | The 95% interval of (capture and ask) minus (guess and ask) is above zero | Report no benefit found |
| **RQ3** | Does BPDR training reduce the effect of note-boundary mistakes? (signed proposal) | Pitch correction error against two matched models | Already tested on 20 public singers: better by 0.49 and 1.13 cents, but about 24 of 25 cents remain | Report as real but too small to be useful |

RQ2 compares five versions: default values, guess only, guess and ask, capture and ask, and everything given correctly. RQ2a can use public recordings and simulated answers. **RQ2b needs new recordings of people**, because nobody in public data heard our chord and count-in.

**What may be new.** A short search found no study that measures how mistakes in *sung* input change generated chords and then uses that to decide what to ask the singer. This needs a full literature review before it is claimed.

**What is not new**
- Recording against a computer beat and finding the key: [MySong (2008)](https://microsoft.com/en-us/research/uploads/prod/2016/02/mysongchi2008.pdf).
- Testing music models with damaged notes: [MIDI Degradation Toolkit (2020)](https://arxiv.org/pdf/2010.00059).
- Correcting sung pitch using harmony: [MIDIBack](https://arxiv.org/pdf/2609.28008) (only the title was seen; read it first).

**The paper in one line:** *what a chord system needs from a singer, and how to get it with the fewest questions.* BPDR is reported inside it as a controlled experiment with a small effect.

## 7. The application

One app: the main web app (`Run-Component1.ps1`, port 8505). It already records, checks, asks questions and hands over. It does not collect key, tempo or genre today. The Studio, panel app and speech-to-singing page become research tools, not products.

**User steps:** choose genre and speed → hear the starting note and count-in → sing → see what was understood → answer a question only if needed → hear the result → get chords.

## 8. Plan

| When | What | Needs |
|---|---|---|
| By 31 December | Demo with the current main app. Real microphone test. Show the results in section 3. Agree this design with Vishwa and Pasan | You |
| January 2027 | Build capture, the key question and the package. Add a small connector so a new recording reaches the chord models. Supervisor agreement. Presentation | Agreement on section 9 |
| January to February | Repeat RQ1 with labelled chords and beats. Freeze the RQ2 rules, then run RQ2a | Pasan's prepared data |
| February to March | RQ2b with real people, plus the listening test | **Ethics approval** |
| March to April | Paper and thesis | |

**Without ethics approval:** answer RQ2a with public recordings and simulated answers, and report it as a small-scale study. RQ2b then stays "built, not evaluated".

## 9. To agree

1. **Vishwa and the supervisor:** may Component 1 also capture and pass on key, tempo and first beat? The proposal gives final melody extraction to Vishwa, and decision D11 leaves notes, key, tempo and chords with their owners.
2. **Pasan:** are 8 bars repeated to 16 acceptable? Can his chord-labelled data be shared for RQ1?
3. **Vishwa:** use a 2048 analysis window in place of 4096. On 15 held-out singers it raised the note score by 0.179 [0.135, 0.221].
4. **Supervisor:** log RQ1 and RQ2 as additions to the signed proposal.

## 10. Built and tested on 22 December

**Built in the main app (hand-off version 0.4)**
- Home chord and count-in before recording. The recording starts half a beat before beat 1, so no chord or click is in it.
- Every value in the package carries its source. Unknown stays unknown, and chords are refused until the key and beat are known.
- For free singing and uploads: **Tap the beat**, and **Check my home note**.
- **Make chords:** accepted recording, then the team's note finder, then Pasan's and Rahul's models. Short takes are repeated to 16 bars. No teammate code was changed.

**RQ2a result.** One run on 15 held-out singers (19 clips). The rule was written first. The first version of the rule was replaced before any held-out audio was used, because a check on other singers showed it had only a 9% chance of finding a benefit. **The main comparison also changed, from "asking" to "key known".** On those other singers "key known" was already very likely to pass, so its success is a confirmation, not a surprise.

| Key given to the chord models | Chords matching the reference | Compared with guessing [95%] |
|---|---|---|
| Always C | 7% | -12.0 [-21.8, -2.8] |
| Guessed | 19% | |
| Guessed, and asked when unsure (80% right answers) | 18% | -1.2 [-4.2, +2.3] |
| **Known** | **34%** | **+14.8 [+2.6, +31.0]** |

- **Knowing the key helps. Asking when unsure was not shown to help.** Even perfect answers gave only +1.4 [-0.6, +4.7]. In 4 of the 10 unsure clips, neither offered key was right.
- **So the design changed:** the key question no longer opens when the app is only unsure. It opens when the tune does not fit the home chord; that case has not been tested. It relies on the guess being right when it is at least 80% sure, and on these singers that was true in only 6 of 9 clips.
- Even with the right key only 34% match, so finding the right notes is the next thing to improve.

**Limits:** the known key is also the key used for the reference, so this is a best case. Answers were simulated. The same tempo was assumed for every version. On the 11 clips with a clear key the gain was +7.4 [-0.8, +21.8], which is not established alone. The singers had been used before for note tests, never for key or chords.

**Not tested:** a real microphone, real singers following the chord and clicks, and how good the chords sound.

## 11. After the first real microphone recording (22 December)

One recording, sung freely without the count-in. It is a trial, not evidence.

| What went wrong | What changed | Check on development data |
|---|---|---|
| No beat was known, so chords were locked and the user saw nothing special | The beat is now guessed and marked as a guess, and chords appear by themselves. Tapping corrects it | 92 clean melodies: right speed 77%, right first beat of the bar 39%. Chords stay 91% the same, against 86% when 120 is assumed |
| The pitch line jumped an octave again and again | Jumps are folded back, only when there are many | 39 clips of good singing: 0 better, 1 slightly worse. Right pitch 94.4% to 94.1% |
| "Good take" for almost one held note | The app now says it heard mostly one note, or little singing | Tests only. The limits are hand-set |

**Seen but not measured:** the team's chord models can stay on one chord for a whole tune, even for a real singer. This belongs to the chord parts and should be raised with their owners.

Files for section 10: `results/studio/context/` (rule, old rule, check, results), `tools/run_rq2a_key_question.py`, `tests/test_musical_context.py`, `tests/test_web_context.py`.
