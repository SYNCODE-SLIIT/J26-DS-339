# Decisions: the final Component 1 (not the 15 January demo)

| Date | Decision | Who |
|---|---|---|
| 27 Dec 2026 | The copy given to the next part may have its pitch steadied, but only on notes our model is sure about. The person's own recording is kept | Owner |
| 27 Dec 2026 | Final promise: humming, singing and reading. Reading holds almost no tune, so "reading works" means: the app notices it, asks for a hum, or offers tunes to choose from (order chosen earlier: hum first, then ideas). It never claims to find a tune in speech | Owner; meaning set by Claude from the owner's earlier answers |
| 27 Dec 2026 | Public users reach it as the first step of the team's full system, not as a page of its own | Owner |
| 27 Dec 2026 | Number of new people not known. Plan for 12, with a smaller test ready | Owner; plan by Claude |
| 27 Dec 2026 | One WAV is still the only thing handed over. No notes, key, beat or chords. 1.2.0 stays frozen for the demo; the new method becomes 2.0 only if it passes its rule | Claude, from the scope rules |
| 27 Dec 2026 | One page for singing, humming and reading (`component1_v2/voice_page`). The person's choice changes only what they hear; `accepted.wav` is always 2.0 on the tune itself. Exception: a made-up idea is itself the tune, so it is handed on | Owner said "do it"; design by Claude |
| 27 Dec 2026 | A stronger "clearly in tune" sound for people, same length and timing, listening only | Owner said "do it"; design by Claude |
| 27 Dec 2026 | The Tune Helper on 1.2.0 stays as it is for the 8 January demo decision | Claude |
| 27 Dec 2026 | Version 2.3 goes further than "only sure notes": for humming the note chooser may move a note to the semitone it finds most likely, also when the sung pitch was between two notes (test: 136 notes fixed, 25 spoiled). Built in because it passed its test; the owner may go back to 2.0 | Claude; confirmed by the owner the same night |
| 28 Dec 2026 | Next improvement is about usable input, not a higher score. All four kinds of bad input count: bad recording, weak humming, reading like speech, too short or unfinished | Owner |
| 28 Dec 2026 | If a recording is too bad: the app repairs what it can by itself, and only then asks, in one simple sentence, for only the part it needs | Owner |
| 28 Dec 2026 | People hear their own voice, clean and in tune; no stronger "finished song" sound | Owner |
| 28 Dec 2026 | Success = both: how well the later components can use the file, and whether people choose our version | Owner |
| 28 Dec 2026 | Open data may be downloaded for training; the data sets used in the final version are listed in Notion | Owner |
| 28 Dec 2026 | Order of work: bad recording, too short or unfinished, weak humming, reading. The first two can be proven without new people | Claude |
| 28 Dec 2026 | The next component ALWAYS gets the repaired file, never the raw recording because a user said no: a raw file would make our component useless and the end result worse | Owner |
| 28 Dec 2026 | If the user says no: ask one plain question ("The tune is wrong" / "The sound is not nice"). Tune wrong: they hum only that part again, or hear another repaired version, and the new repair is handed on. Sound not nice: only the listening file changes. After the tries, the best repaired version goes on | Owner asked for a way; design by Claude |
| 28 Dec 2026 | Measure with the next part's own code as it is: same notes, key and beat from bad input as from the clean recording. Used as a measure only, never handed over | Owner |
| 28 Dec 2026 | Deep search first (methods and open data), then build | Owner |
| 29 Dec 2026 | The note chooser (Transformer) stays on for humming | Owner |
| 29 Dec 2026 | The 15 January demo uses the newest version, 2.4, not 1.2.0. It runs from `team_demo` (a copy of the shared demo; nobody's files are changed) | Owner; the copy is by Claude |
| 29 Dec 2026 | Our page makes an untrained person's hum musical (note chooser always on) and asks again when no tune is heard. The 2.4 connector for the demo is not changed | Owner asked for it; how, by Claude |
| 29 Dec 2026 | The panel sees our page live first (port 8530), then the team demo with a saved clip (port 8765). No live hum through the whole system | Owner |
| 29 Dec 2026 | If no tune is heard after two questions, stop and send nothing on; the person can still choose "Use it anyway". This changes the 28 December rule that a repaired file is always handed on | Owner |
| 29 Dec 2026 | The button "I can't hum it, give me ideas" is hidden for now; the code stays | Owner |
| 29 Dec 2026 | A hum is corrected in pitch only; timing and length stay as sung | Owner |
| 29 Dec 2026 | The team demo stays as it is: there the note chooser runs only for clips recognised as humming | Owner |
| 29 Dec 2026 | The laptop microphone is used on 15 January (a headset was advised, because three takes that day had only 3 to 8 dB of voice above noise) | Owner |
| 29 Dec 2026 | Backup if the live recording fails: a good hum of the owner, recorded before, loaded with "Use a sound file instead" | Owner |
| 29 Dec 2026 | Work is committed on this laptop only, not pushed, without a co-author line | Owner |
| 29 Dec 2026 | The newest result is not good enough in two ways: wrong or missing tune, and the voice sounds unnatural. Both are worked on, the tune first | Owner |
| 29 Dec 2026 | The page also plays what the next step hears, before and after our repair; for listening only, the sent file stays the same | Owner |
| 29 Dec 2026 | The owner hums nothing special ("just la la la"). So the main version stays close to what was sung; a second version, picked by ear, may move notes further. It is never called "right" or "wrong" | Claude |
| 29 Dec 2026 | Taken back: no second, "more musical" version. After our repair the notes already fit one scale (owner's take: 2 of 10 outside as sung, 0 after; 54 practice clips: 23% to 3%), so it would change nothing | Claude |
| 29 Dec 2026 | Speech-like singing: the tune comes from a short hum by the same person, never guessed from the spoken part and not made up | Owner |
| 29 Dec 2026 | Somebody who cannot hum either is stopped kindly, with a tip; no ideas button before 15 January | Owner |
| 29 Dec 2026 | The owner records 5 half-sung takes with the words, songs they can name, plus a hum of each. First real examples of this case; one person, so a first look, not proof | Owner |
| 29 Dec 2026 | The three takes of the morning of 29 December (called 89 to 100% spoken) are not used as examples: the owner is not sure what they were, and they are noisy | Claude |
| 29 Dec 2026 | When the page knows which part is only spoken, it asks for that part, not for the whole tune | Claude |

Deferred: final test on new people (needs ethics approval), and where the full system is hosted (a team decision).

**28 December, how "never the raw file" was built (decided by Claude under the owner's rule):** with no tune found, nothing is handed on and the page asks for a hum. "The tune is wrong" gives a new repaired file: hum one place, hum all, or the other version (notes as sung or as meant). A good take where nothing needed repair is handed on as checked; extra changes only to look busy would do harm. The restart question comes only when the beginning of the tune is heard twice with a pause between; the "time ran out" question only when the voice still sounds at the 20 s limit, because asking on every loud ending was wrong for 34 of 80 complete practice recordings.
The connector for the team's demo (version 2 only) follows the same rule: a clip taken for talking is repaired all the same; no voice, too few notes, over 20 seconds or a fault stops the run with the reason. The frozen demo connector of 1.2.0 still hands on the plain clip in those cases and was not changed.
