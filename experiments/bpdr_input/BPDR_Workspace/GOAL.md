# Goal: Component 1 (J26-DS-339)

Rewritten 27 December 2026. The owner asked for a better model for the paper and for a public app, with a novelty, and said they cannot choose the path; the path below was chosen by Claude. Older version: `bpdr_sts/archive_2026-12-23_before_reader/GOAL_before_2026-12-27.md` (its checks on notes, key, beat and chords belong to other members since the scope rules of 26 December).

## Goal
Anyone, also without musical knowledge, can sing, hum or read into Component 1, and the next component, which cannot be changed, reads the tune they meant better than from the raw recording.

## Main claim for the paper
Softening the voice for a moment at note changes, steered by what a FIXED note reader answers, repairs the time blur of long-window readers. The study shows when it works (long windows), when it does not (short windows, a neural reader, much less on trained singers), and a check without labels that hints which case one has. (Not the claim: the note finder, hum-to-words, tune suggestions, pitch repair. These are known kinds of work.)

## Done when
| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | New people: the fixed reader finds at least 5 points more notes than from the raw recording, interval above zero | Humming met, singing not | 45.2 to 54.8 (version 1.1, 59 clips, 2 men); singing 28.5 to 30.9 (version 1.0). Version 1.2: +8.3 [6.0, 10.6] on 30 hums not used for this method (the finder learned from them), +6.6 [2.5, 11.0] on 6 sung parts never scored. Not new people |
| 1b | Version 2.3 (27 December): better than 2.0 on hums never used to test or choose a version | Humming met, singing not improved | 117 hums, one run: untouched 48.7, 2.0 63.2, 2.3 67.9 (+4.7 [2.7, 6.9]); the people were left out of the models but known to the project. Singing: practice only, 53.3 |
| 2 | The same method helps a SECOND, different reader by a useful amount (3 points) | **Not met** | Basic Pitch: +0.7 [0.2, 1.3] on hums, +0.6 [0.1, 1.2] on singing. Above zero (the first form of this check) but too small to matter. The method fits one long-window reader |
| 3 | The Tune Helper versions do not harm the true tune: notes against the true notes not worse than 1.2.0 | Met for sung recordings; for read words only the order of the notes | Order of notes: all versions within 3 points of 1.2.0. Right note at the right time: 58.5; singing made better 58.6; words on a hum 30.0 and 46.8. So the hum is handed on, the sung words are a separate file |
| 4 | Words stay clear when read words are sung: at least 90% on new people | Not met by the present version, small sample | Old syllable finder 94.1% (12 people). The open one now in the app 88.9% on 10 sentences of 5 people; the old one had 86.3% on the same ones |
| 5 | A wider search finds no earlier work with the same main claim, or the claim is narrowed | In progress | Nine searches so far; claim narrowed (see below) |
| 6 | Every model and data set in the public app may be released | In progress | Table in `RELEASE_LICENCES.md`: the syllable finder now learned only from CC BY data. Two parts still learned from NUS-48E (research only): the talking or singing check and the finder of unclear parts; versions trained on open data did not pass (27 December) |
| 7 | At least 12 people use the app and prefer the result | Not started | Needs ethics approval |

## Out of scope
Notes, key, beat or chords as an output (other members). Guessing a real song from speech. Changing the other components.

## Constraints
Demo 15 January 2027, panel January 2027, thesis April 2027. No recordings of other people before ethics approval. Spent test sets are never used again. One attempt per check, rule written first, failures reported.

## Prior work on the main claim (check 5, first pass 27 December; not finished)
The broad idea is KNOWN and must not be claimed: changing the input for a frozen or black-box model. In speech: [training a speech enhancer on the error of a black-box recognizer](https://arxiv.org/pdf/2110.05968), [choosing between the enhanced and the original signal for a black-box recognizer](https://arxiv.org/html/2201.03881.pdf). In music: [a learned change of the input before a frozen model, instrument recognition](https://arxiv.org/pdf/2211.08379), [music genre](https://arxiv.org/pdf/2211.01317). In four searches we did not find it done for writing down notes from singing or humming, with edits per note in the recording itself. Claim only that narrow part, and only as "we did not find".
